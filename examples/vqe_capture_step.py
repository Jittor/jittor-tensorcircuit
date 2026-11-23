"""Replay a deterministic VQE value-and-gradient step."""

import jittor as jt

from _vqe import INITIAL_ANGLES, make_problem


def main():
    backend, energy = make_problem()
    angles = backend.convert_to_tensor(INITIAL_ANGLES)
    step = backend.capture_step(
        backend.value_and_grad(energy), record=bool(jt.flags.use_cuda)
    )
    try:
        for index in range(5):
            value, gradient = step(angles)
            print(f"step {index}: energy =", backend.numpy(value))
            angles = angles - 0.1 * gradient
        print("replays:", step.stats["replayed"])
    finally:
        step.invalidate()


if __name__ == "__main__":
    main()
