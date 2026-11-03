"""Continue fixed-core validation with separate follow-up receipts."""

import importlib.util
from pathlib import Path

STATE = Path(__file__).resolve().parent
BASE_STATE = STATE.parent / "plugin-closeout-20261103.aon0T8"
spec = importlib.util.spec_from_file_location("closeout_validation", BASE_STATE / "run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.STATE = STATE
original_environment = base.environment


def environment(device, purpose="unit"):
    env = original_environment(device, purpose)
    if (device, purpose) == ("cpu", "unit"):
        env["JITTOR_HOME"] = str(BASE_STATE / "unit-cpu")
    return env


base.environment = environment
execute = base.execute
snapshot = base.snapshot
PLUGIN = base.PLUGIN
CORE = base.CORE
PYTHON = base.PYTHON

if __name__ == "__main__":
    raise SystemExit(base.main())
