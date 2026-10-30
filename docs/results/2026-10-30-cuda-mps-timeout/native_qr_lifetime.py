"""CUDA-only native QR lifetime probe; no TensorCircuit/plugin imports.

GC is disabled deliberately to isolate Python cycles. Timings are diagnostic.
Compare full QR reconstruction and the gradient of ||Q||^2 + ||R||^2 with
NumPy's ||A||^2 + k and 2*A. Every result is released before the next call.
"""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import time
import numpy as np
import jittor as jt


def counts():
    classes = [obj for obj in gc.get_objects()
               if isinstance(obj, type) and obj.__module__ == 'jittor.linalg.decompositions'
               and obj.__qualname__ == 'qr.<locals>._QR']
    captures = 0
    for cls in classes:
        method = cls.__dict__['grad']
        for name, cell in zip(method.__code__.co_freevars, method.__closure__ or ()):
            if name == 'x' and isinstance(cell.cell_contents, jt.Var):
                captures += 1
    return dict(live_ops=jt.number_of_lived_ops(),live_vars=jt.number_of_lived_vars(),
                holders=jt.number_of_hold_vars(), qr_classes=len(classes),
                qr_classes_capturing_input_var=captures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--forward-only', action='store_true')
    parser.add_argument('--no-grad', action='store_true')
    parser.add_argument('--retain-graph', type=int, choices=[0,1], default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    jt.flags.use_cuda = 1
    jt.set_device(0)
    data = np.array([[2+.2j,.3-.1j],[.1+.4j,1.5+.1j],[.4-.2j,.1+.2j]],dtype=np.complex64)
    base = jt.array(data)
    base.sync(device_sync=True,weak_sync=False)
    assert base.location() == 'device' and int(base.device_id)==0
    def once():
        x = base * 1.01
        q,r = jt.linalg.qr(x)
        loss = (q*q.conj()).real.sum() + (r*r.conj()).real.sum()
        grad = None if args.forward_only else jt.grad(loss,x,retain_graph=bool(args.retain_graph))
        outputs = [q,r,loss] if grad is None else [q,r,loss,grad]
        jt.sync(outputs,device_sync=True,weak_sync=False)
        for value in outputs:
            assert value.location() == 'device' and int(value.device_id)==0
        np.testing.assert_allclose(q.numpy() @ r.numpy(),data*1.01,rtol=2e-4,atol=2e-5)
        np.testing.assert_allclose(loss.numpy(),np.sum(np.abs(data*1.01)**2)+2,rtol=2e-4,atol=2e-5)
        if grad is not None:
            np.testing.assert_allclose(grad.numpy(),2*data*1.01,rtol=2e-4,atol=2e-5)
    if args.no_grad and not args.forward_only:
        parser.error('--no-grad requires --forward-only')
    scope = jt.no_grad if args.no_grad else nullcontext
    with scope():
        once()
    gc.collect()
    gc.disable()
    before = counts()
    rows = []
    for index in range(args.steps):
        t0 = time.perf_counter()
        with scope():
            once()
        rows.append(dict(step=index+1,seconds=time.perf_counter()-t0,counts=counts()))
    t0 = time.perf_counter()
    collected = gc.collect()
    after = counts()
    gc_seconds = time.perf_counter()-t0
    extra_collections = []
    for _ in range(64):
        number = gc.collect()
        extra_collections.append(dict(objects=number, counts=counts()))
        if number == 0:
            break
    gc.enable()
    result = dict(status='ok',before=before,steps=rows,after_collect=after,
                  collected=collected,gc_seconds=gc_seconds,jittor_file=jt.__file__,
                  no_plugin_or_tensorcircuit=True,device='cuda',dtype='complex64',
                  forward_only=args.forward_only,no_grad=args.no_grad,
                  retain_graph=bool(args.retain_graph),extra_collections=extra_collections)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
