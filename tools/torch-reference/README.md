# PyTorch reference environment

This uv project pins the CPU-only PyTorch reference used by differential tests.
It intentionally does not contain Jittor, the Jittor plugin, CuPy, or CUDA wheels.

Install `uv`, then run from the plugin repository root:

```bash
scripts/setup_torch_reference.sh
source scripts/activate_cpu.sh
python -m pytest -q -m reference --jittor-device=cpu
```

The environment uses Python 3.11.13 and the same TensorCircuit-NG Git commit
as [`requirements/source.txt`](../../requirements/source.txt). The setup script
prints the interpreter path under `${XDG_CACHE_HOME:-$HOME/.cache}`. Set
`JTTC_TORCH_PYTHON=/absolute/path/to/python` to use an existing environment.
