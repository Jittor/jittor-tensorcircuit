"""Upload TensorCircuit gate and channel constants in their final dtype."""

from functools import wraps
from math import isqrt
import sys
from typing import Any, Optional

import numpy as np


def _install_channels(tc: Any) -> None:
    import jittor as jt

    channels = tc.channels
    dm = tc.DMCircuit2

    def root(a: Any) -> Any:
        # Python floats enter convert_to_tensor as float32. NumPy scalars
        # keep their precision until the explicit real cast in channels._sqrt.
        if type(a) is float:
            a = np.float32(a)
        return np.sqrt(np.asarray(a, dtype=tc.cons.rdtypestr)).astype(tc.cons.dtypestr)

    def gate(matrix: Any) -> Any:
        m = np.array(matrix, dtype=tc.cons.dtypestr, order="C", copy=True)
        m.setflags(write=False)
        t = jt.array(m, dtype=tc.cons.dtypestr).stop_grad()
        t._jittor_host_matrix = ((t.id, t._autograd_version()), m)
        return channels.Gate(t)

    def depolarizing(px: Any, py: Any, pz: Any) -> Any:
        probs = (1 - px - py - pz, px, py, pz)
        return [
            root(p)
            * np.asarray(getattr(tc.gates, f"_{axis}_matrix"), dtype=tc.cons.dtypestr)
            for p, axis in zip(probs, "ixyz")
        ]

    def amplitude(gamma: Any, p: Any) -> Any:
        a, b = root(p), root(1 - p)
        c, d = root(1 - gamma), root(gamma)
        # Keep the products in the configured precision even for NumPy
        # versions that promote scalar-array operations by scalar value.
        return [
            [[a, 0], [0, a * c]],
            [[0, a * d], [0, 0]],
            [[b * c, 0], [0, b]],
            [[0, 0], [b * d, 0]],
        ]

    def phase(gamma: Any) -> Any:
        return [[[1, 0], [0, root(1 - gamma)]], [[0, 0], [0, root(gamma)]]]

    def reset() -> Any:
        return [[1, 0], [0, 0]], [[0, 1], [0, 0]]

    def factory(original: Any, build: Any, name: str, unitary: bool) -> Any:
        @wraps(original)
        def channel(*args: Any, **kwargs: Any) -> Any:
            if tc.backend.name != "jittor" or not all(
                isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, (bool, np.bool_))
                for v in (*args, *kwargs.values())
            ):
                return original(*args, **kwargs)
            return channels.KrausList(
                [gate(m) for m in build(*args, **kwargs)], name=name, is_unitary=unitary
            )

        return channel

    def host_matrix(k: Any) -> Any:
        t = getattr(k, "tensor", k)
        if isinstance(t, np.ndarray):
            return np.asarray(t, dtype=tc.cons.dtypestr)
        if not isinstance(t, jt.Var) or not t.is_stop_grad():
            return None
        marker = getattr(t, "_jittor_host_matrix", None)
        if marker is None:
            return None
        stamp, m = marker
        if (
            stamp == (t.id, t._autograd_version())
            and m.shape == tuple(t.shape)
            and m.dtype.name == str(t.dtype) == tc.cons.dtypestr
            and not m.flags.writeable
        ):
            return m
        return None

    original_super = channels.kraus_to_super_gate

    @wraps(original_super)
    def kraus_to_super_gate(kraus_list: Any) -> Any:
        if tc.backend.name != "jittor" or not isinstance(kraus_list, (list, tuple)):
            return original_super(kraus_list)
        matrices = []
        for k in kraus_list:
            m = host_matrix(k)
            if m is None:
                return original_super(kraus_list)
            d = isqrt(m.size)
            matrices.append(m.reshape(d, d))
        if not matrices:
            return original_super(kraus_list)
        result = np.kron(matrices[0], matrices[0].conj())
        for m in matrices[1:]:
            result += np.kron(m, m.conj())
        return jt.array(result, dtype=tc.cons.dtypestr)

    original_apply = dm.apply_general_kraus

    @wraps(original_apply)
    def apply_general_kraus(self: Any, kraus: Any, *index: Any, **kws: Any) -> Any:
        # Preserve host provenance through DMCircuit2's Gate/cast conversion.
        if (
            tc.backend.name == "jittor"
            and isinstance(kraus, (list, tuple))
            and any(isinstance(k, np.ndarray) for k in kraus)
        ):
            kraus = [gate(k) if isinstance(k, np.ndarray) else k for k in kraus]
        return original_apply(self, kraus, *index, **kws)

    dm.apply_general_kraus = dm.general_kraus = apply_general_kraus
    replacements = {original_super: kraus_to_super_gate}
    for method, build, label, unitary in (
        ("depolarizing", depolarizing, "depolarizing", True),
        ("amplitudedamping", amplitude, "amplitude_damping", False),
        ("phasedamping", phase, "phase_damping", False),
        ("reset", reset, "reset", False),
    ):
        original = getattr(channels, method + "channel")
        wrapped = factory(original, build, label, unitary)
        replacements[original] = wrapped
        # TensorCircuit binds the factory in a closure at class creation.
        # Reuse its generator to preserve status/name handling and QIR.
        apply = dm.apply_general_kraus_delayed(wrapped)
        apply.__doc__ = getattr(dm, method).__doc__
        setattr(dm, method, apply)

    # Includes imports under aliases, notably densitymatrix.kraus_to_super_gate.
    by_id = {id(old): new for old, new in replacements.items()}
    for name, module in tuple(sys.modules.items()):
        if module and (name == "tensorcircuit" or name.startswith("tensorcircuit.")):
            for attr, obj in tuple(vars(module).items()):
                if id(obj) in by_id:
                    setattr(module, attr, by_id[id(obj)])


def install_host_casts() -> None:
    import tensorcircuit as tc
    from tensorcircuit import channels

    original = tc.gates.num_to_tensor
    if getattr(original, "_jittor_host_cast", False):
        return

    @wraps(original)
    def num_to_tensor(*num: Any, dtype: Optional[str] = None) -> Any:
        if tc.backend.name != "jittor":
            return original(*num, dtype=dtype)
        target = tc.cons.dtypestr if dtype is None else dtype
        items = [tc.backend.cast(n, dtype=target) for n in num]
        return items[0] if len(items) == 1 else items

    setattr(num_to_tensor, "_jittor_host_cast", True)
    # TensorCircuit imports both names by value in several submodules.
    for name, module in tuple(sys.modules.items()):
        if name.startswith("tensorcircuit"):
            for attr in ("num_to_tensor", "array_to_tensor"):
                if getattr(module, attr, None) is original:
                    setattr(module, attr, num_to_tensor)

    _install_channels(tc)

    # Some releases upload channel probabilities separately in _sqrt.
    sqrt = getattr(channels, "_sqrt", None)
    if sqrt is None:
        return

    @wraps(sqrt)
    def channel_sqrt(a: Any) -> Any:
        if tc.backend.name != "jittor" or type(a) is not float:
            return sqrt(a)
        # Match convert_to_tensor's float32 inference before the real cast.
        real = np.asarray(np.float32(a), dtype=tc.cons.rdtypestr)
        return tc.backend.cast(np.sqrt(real), dtype=tc.cons.dtypestr)

    channels._sqrt = channel_sqrt
