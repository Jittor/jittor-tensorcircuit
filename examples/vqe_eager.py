"""Evaluate a two-qubit VQE energy and its gradient in eager mode."""

from _vqe import INITIAL_ANGLES, make_problem


def main():
    backend, energy = make_problem()
    angles = backend.convert_to_tensor(INITIAL_ANGLES)
    value, gradient = backend.value_and_grad(energy)(angles)
    print("energy:", backend.numpy(value))
    print("gradient:", backend.numpy(gradient))


if __name__ == "__main__":
    main()
