"""Pure parser/CLI checks; runnable with pytest --noconftest without Jittor."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_documentation.py"
SPEC = importlib.util.spec_from_file_location("documentation_tool", TOOL)
assert SPEC is not None and SPEC.loader is not None
documentation_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(documentation_tool)


def guide(names=None):
    if names is None:
        names = documentation_tool.BLOCK_NAMES
    return "\n".join(
        f".. code-block:: python\n   :name: {name}\n\n   result = 1\n" for name in names
    )


def test_parser_extracts_named_blocks_in_order():
    result = documentation_tool.parse_named_blocks(guide())
    assert tuple(result) == documentation_tool.BLOCK_NAMES
    assert all(code == "result = 1\n" for code in result.values())


def test_parser_preserves_python_indentation_and_ignores_other_examples():
    source = ".. code-block:: python\n\n   ignored = True\n\n" + guide()
    source = source.replace("   result = 1", "   if True:\n       result = 1", 1)
    result = documentation_tool.parse_named_blocks(source)
    assert result["jittor-setup"] == "if True:\n    result = 1\n"
    assert "ignored" not in "".join(result.values())


def test_parser_accepts_additional_rst_options_and_nested_directive():
    source = guide().replace(
        "   :name: jittor-setup", "   :linenos:\n   :name: jittor-setup", 1
    )
    source = "\n".join("   " + line if line else line for line in source.splitlines())
    assert tuple(documentation_tool.parse_named_blocks(source)) == (
        documentation_tool.BLOCK_NAMES
    )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (guide(documentation_tool.BLOCK_NAMES[:-1]), "Missing"),
        (guide() + guide(("jittor-bell",)), "Duplicate"),
        (guide().replace("jittor-bell", "jittor-typo"), "Unknown"),
        (guide(tuple(reversed(documentation_tool.BLOCK_NAMES))), "order"),
        (guide().replace("   result = 1", "", 1), "Empty"),
        (
            guide().replace(
                ":name: jittor-setup", ":name: jittor-setup\n   :name: jittor-bell"
            ),
            "more than one",
        ),
    ],
)
def test_parser_rejects_incomplete_or_ambiguous_guide(source, message):
    with pytest.raises(ValueError, match=message):
        documentation_tool.parse_named_blocks(source)


def test_parser_rejects_python_syntax_errors():
    with pytest.raises(SyntaxError):
        documentation_tool.parse_named_blocks(guide().replace("result = 1", "if :", 1))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cli_requires_explicit_valid_profile(tmp_path, device):
    source = tmp_path / "guide.rst"
    source.write_text(guide(), encoding="utf-8")
    result = documentation_tool.parse_args(
        ["--source", str(source), "--device", device]
    )
    assert result.device == device
    assert result.source == source


@pytest.mark.parametrize("args", [[], ["--device", "tpu"], ["--source", "missing.rst"]])
def test_cli_rejects_missing_or_invalid_arguments(args):
    with pytest.raises(SystemExit) as caught:
        documentation_tool.parse_args(args)
    assert caught.value.code == 2


def test_cli_rejects_missing_source_before_loading_runtime(tmp_path):
    with pytest.raises(SystemExit) as caught:
        documentation_tool.main(
            ["--source", str(tmp_path / "missing.rst"), "--device", "cpu"]
        )
    assert caught.value.code == 2


def test_import_and_help_need_no_framework():
    process = subprocess.run(
        [sys.executable, "-S", str(TOOL), "--help"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "--device {cpu,cuda}" in process.stdout


def test_missing_blocks_fail_before_loading_runtime(tmp_path):
    source = tmp_path / "guide.rst"
    source.write_text("No examples here.\n", encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-S", str(TOOL), "--source", str(source), "--device", "cpu"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert process.returncode != 0
    assert "Missing Jittor example blocks" in process.stderr
    assert "ModuleNotFoundError" not in process.stderr
