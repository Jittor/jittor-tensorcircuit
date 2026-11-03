"""Native isolated PyTorch distribution/CUDA smoke; no benchmark timings."""
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys

STATE = Path(__file__).resolve().parent
ROOT = STATE.parents[2]
spec = importlib.util.spec_from_file_location("torch_source_checks", ROOT / "jittor-tensorcircuit/tools/performance/worker.py")
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
for key in tuple(os.environ):
    if key.startswith(("JT_BUILD_", "JITTOR_", "JTCUDA_")) or key in ("PYTHONPATH", "nvcc_path", "conv_opt", "CUDA_HOME", "CUDA_PATH", "CPATH", "LD_LIBRARY_PATH", "LIBRARY_PATH"):
        os.environ.pop(key, None)

import torch
import numpy as np

helpers.validate_pytorch(torch)
assert torch.__version__ == "2.5.1+cu121" and torch.cuda.is_available()
assert "jittor" not in sys.modules
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
x = torch.tensor([2 + 1j, 1 - 3j], device="cuda:0", dtype=torch.complex64, requires_grad=True)
loss = torch.real(x * x.conj()).sum()
gradient, = torch.autograd.grad(loss, x)
torch.cuda.synchronize()
assert x.device == gradient.device == loss.device == torch.device("cuda:0")
np.testing.assert_allclose(loss.detach().cpu().numpy(), 15)
np.testing.assert_allclose(gradient.detach().cpu().numpy(), [4 + 2j, 2 - 6j])
result = dict(status="passed", torch_version=torch.__version__, torch_file=torch.__file__,
              cuda_version=torch.version.cuda, device_name=torch.cuda.get_device_name(0),
              device=str(x.device), gradient=repr(gradient.detach().cpu().numpy()),
              versions={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "tensorcircuit-ng", "tensornetwork-ng")},
              tensorcircuit_install=json.loads(importlib.metadata.distribution("tensorcircuit-ng").read_text("direct_url.json")))
output = STATE / "torch-cuda-smoke-result.json"
assert not output.exists(), output
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
