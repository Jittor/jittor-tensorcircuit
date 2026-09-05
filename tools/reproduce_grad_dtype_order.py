"""Check dtype-order-dependent Jittor gradients without TensorCircuit or PyTorch.

Run from the repository root after sourcing scripts/activate_cpu.sh.
"""

import argparse

import jittor as jt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dtypes", nargs="+", default=["float32", "float64", "complex64", "complex128"]
    )
    parser.add_argument("--stop-fuse", action="store_true")
    parser.add_argument("--no-fuse", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not jt.compiler.has_cuda:
        parser.error("CUDA requires scripts/activate_gpu_jtcuda.sh")
    jt.flags.use_cuda = int(args.device == "cuda")
    jt.flags.no_fuse = int(args.no_fuse)

    def boundary(value):
        return value.stop_fuse() if args.stop_fuse else value

    def norm(value):
        product = boundary(value * boundary(jt.conj(value)))
        real = (
            boundary(jt.real(product)) if "complex" in str(product.dtype) else product
        )
        return boundary(real.sum())

    def loss(first, second):
        return boundary(norm(first) + boundary(3 * norm(second)))

    failures = []
    for dtype in args.dtypes:
        data = np.array([0.4, -0.7], dtype=dtype)
        if "complex" in dtype:
            data += np.array([0.2j, -0.3j], dtype=dtype)
        x = jt.array(data, dtype=dtype)
        first, second = x.clone(), x.clone()
        value = loss(first, second)
        gradients = jt.grad(value, [first, second])
        outputs = {"value": value, "first": gradients[0], "second": gradients[1]}
        for name, other in (("selected", x), ("closure", x), ("related", 2 * x)):
            target = x.clone()
            outputs[name] = jt.grad(loss(target, other), target)
        first, second = x.clone(), x.clone()
        gradients = jt.grad(loss(first, second), [first, second])
        outputs["tree_first"], outputs["tree_second"] = gradients
        for name, output in outputs.items():
            actual = output.numpy()
            expected = (
                4 * np.sum(np.real(data * np.conj(data)))
                if name == "value"
                else (6 if name in ("second", "tree_second") else 2) * data
            )
            print(dtype, name, actual, "expected", expected, flush=True)
            try:
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
            except AssertionError:
                failures.append((dtype, name))
    if failures:
        raise AssertionError(f"Incorrect gradients/values: {failures}")
    print("All dtype-order checks passed", flush=True)


if __name__ == "__main__":
    main()
