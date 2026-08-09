# PyTorch reference environment

This uv project pins the CPU-only PyTorch reference used by differential tests.
It intentionally does not contain Jittor, the Jittor plugin, CuPy, or CUDA wheels.

From the plugin repository root run:

```bash
scripts/setup_torch_reference.sh
source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

The setup script puts the environment below the local cache directory instead of
the JuiceFS workspace because importing Python packages with many small files from
JuiceFS is unnecessarily slow. Override the interpreter with
`JTTC_TORCH_PYTHON=/absolute/path/to/python` when needed.
