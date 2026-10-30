"""Small CUDA Function ownership controls, no plugin/TensorCircuit."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import jittor as jt


class Saved(jt.Function):
    def execute(self, x):
        self.x = x
        return x*x
    def grad(self, dy):
        return 2*self.x*dy


class Detached(jt.Function):
    def execute(self, x):
        self.x = x.detach()
        return x*x
    def grad(self, dy):
        return 2*self.x*dy


class Stateless(jt.Function):
    def execute(self, x):
        return 2*x
    def grad(self, dy):
        return 2*dy


def closure_square(x):
    class Closure(jt.Function):
        def execute(self, xt):
            return xt*xt
        def grad(self, dy):
            return 2*x*dy
    return Closure.apply(x)


def counts():
    return dict(ops=jt.number_of_lived_ops(),vars=jt.number_of_lived_vars(),
                holders=jt.number_of_hold_vars())


def run(case, backward, retain):
    base = jt.array(np.array([1.5,2.5],dtype=np.float32))
    def once():
        x = base + .25
        if case == 'native':
            y = x*x
        elif case == 'saved':
            y = Saved.apply(x)
        elif case == 'detached':
            y = Detached.apply(x)
        elif case == 'stateless':
            y = Stateless.apply(x)
        else:
            y = closure_square(x)
        out = [y]
        if backward:
            out.append(jt.grad(y.sum(),x,retain_graph=retain))
        jt.sync(out,device_sync=True,weak_sync=False)
        for value in out:
            assert value.location()=='device' and int(value.device_id)==0
        expected_x = np.array([1.75,2.75],dtype=np.float32)
        np.testing.assert_allclose(y.numpy(),2*expected_x if case=='stateless' else expected_x**2)
        if backward:
            np.testing.assert_allclose(out[1].numpy(),np.full(2,2) if case=='stateless' else 2*expected_x)
    once()
    gc.collect()
    gc.disable()
    before = counts()
    rows = []
    for _ in range(20):
        once()
        rows.append(counts())
    n = gc.collect()
    after = counts()
    gc.enable()
    return dict(case=case,backward=backward,retain_graph=retain,before=before,
                steps=rows,after_collect=after,collected=n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    jt.flags.use_cuda=1
    jt.set_device(0)
    rows = []
    for case in ['native','stateless','saved','detached','closure']:
        for backward,retain in [(False,True),(True,True),(True,False)]:
            row = run(case,backward,retain)
            rows.append(row)
            print(json.dumps(row),flush=True)
    args.output.write_text(json.dumps(dict(status='ok',cases=rows),indent=2)+'\n')


if __name__=='__main__':
    main()
