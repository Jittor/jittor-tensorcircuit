"""Minimal unpatched public TensorCircuit/TensorNetwork complex SVD oracle check."""
import importlib.metadata
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import tensorcircuit as tc
from tensornetwork.backends.pytorch import decompositions

assert "jittor" not in sys.modules
tc.set_dtype("complex64")
backend = tc.set_backend("pytorch")
matrix = torch.tensor([[2 + 0.1j, 0.4 - 0.2j], [0.3 + 0.5j, 1.2 - 0.4j]], dtype=torch.complex64)
u, s, vh, discarded = backend.svd(matrix)
nu, ns, nvh = torch.linalg.svd(matrix, full_matrices=False)
public_error = torch.max(torch.abs((u * s) @ vh - matrix)).item()
native_error = torch.max(torch.abs((nu * ns) @ nvh - matrix)).item()
reference = np.linalg.svd(matrix.numpy(), compute_uv=False)
result = dict(
    status="incorrect-reference-reconstruction" if public_error > 2e-5 else "passed",
    torch_version=torch.__version__, torch_file=torch.__file__,
    tensorcircuit_version=tc.__version__, tensorcircuit_file=tc.__file__,
    tensornetwork_version=importlib.metadata.version("tensornetwork-ng"),
    decomposition_file=decompositions.__file__, device=str(matrix.device),
    decomposition_sha256=hashlib.sha256(Path(decompositions.__file__).read_bytes()).hexdigest(),
    public_reconstruction_max_abs=public_error,
    native_reconstruction_max_abs=native_error,
    public_singular_values_max_abs=float(np.max(np.abs(s.numpy() - reference))),
    discarded_shape=list(discarded.shape),
    public_vh_matches_native_plain_transpose=bool(torch.allclose(vh, nvh.conj(), rtol=2e-4, atol=2e-5)),
    public_singular_values_dtype=str(s.dtype),
)
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix(".json")
assert not path.exists(), "Use a new output filename; preserve previous diagnostic evidence"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
assert native_error < 2e-5, "Native control failed; do not classify the public adapter"
raise SystemExit(2 if public_error > 2e-5 else 0)
