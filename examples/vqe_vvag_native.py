"""Evaluate energies and gradients for a batch in one native Jittor graph."""

import numpy as np

from _vqe import INITIAL_ANGLES, make_problem


def main():
    backend, energy = make_problem()
    batch = np.stack([INITIAL_ANGLES, -INITIAL_ANGLES, INITIAL_ANGLES * 0.5])
    angles = backend.convert_to_tensor(batch)
    values, gradients = backend.vvag(energy, native=True)(angles)
    print("energies:", backend.numpy(values))
    print("gradients:", backend.numpy(gradients))


if __name__ == "__main__":
    main()
