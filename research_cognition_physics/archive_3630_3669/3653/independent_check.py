"""Two local divergence probes of a finite spin-quadrupole host.  NumPy only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def parameters():
    current = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE / current["original_material"]).read_text(encoding="utf-8"))
    return old["exchange_gradient"], current["divergence_exchange_lambda"]


def continuum(r, axis1, axis2, kappa, penalty):
    vec = np.array(r, dtype=float)
    dist = np.linalg.norm(vec)
    transverse = 1 / (2 * kappa + penalty)
    longitudinal = 2 / (3 * kappa + 2 * penalty)
    angular = float(axis1 == axis2) - 3 * vec[axis1] * vec[axis2] / dist**2
    return (longitudinal - transverse) * angular / (4 * math.pi * dist**3)


def propagator(size, receiver, emitter, kappa, penalty):
    # Half spectrum on z because both real-space probes are Hermitian.
    f = 2 * np.pi * np.fft.fftfreq(size)
    z = 2 * np.pi * np.fft.rfftfreq(size)
    axes = (f[:, None, None], f[None, :, None], z[None, None, :])
    d = [np.sin(x) for x in axes]
    dsq = sum(x*x for x in d)
    lap = sum(4 * np.sin(x/2)**2 for x in axes)
    st = kappa*lap + 0.5*penalty*dsq
    sl = kappa*lap + 2*penalty*dsq/3
    # The two local derivative probes exactly miss the constant zero mode.
    st[0, 0, 0] = sl[0, 0, 0] = 1
    kernel = kappa*lap*d[receiver]*d[emitter]/(6*st*sl)
    if receiver == emitter:
        kernel += dsq/(2*st)
    return np.fft.irfftn(kernel, s=(size,)*3, axes=(0, 1, 2))


def cg_real_space(kappa, penalty):
    # All five host coordinates retained; local signed sources on six neighbours.
    size = 12
    coef = np.zeros((5, 3, 3))
    coef[0] = np.diag([1.,-1.,0.])/np.sqrt(2)
    coef[1] = np.diag([1.,1.,-2.])/np.sqrt(6)
    for a, (i,j) in enumerate(((0,1),(0,2),(1,2)), 2):
        coef[a,i,j] = coef[a,j,i] = 1/np.sqrt(2)

    def central(x, axis):
        return (np.roll(x,-1,axis=axis)-np.roll(x,1,axis=axis))/2

    def div(x):
        return sum(central(x,i) @ coef[:,i,:] for i in range(3))

    def adjoint(y):
        return -sum(central(y,i) @ coef[:,i,:].T for i in range(3))

    def stiffness(x):
        lap = sum(2*x-np.roll(x,1,axis=i)-np.roll(x,-1,axis=i) for i in range(3))
        return kappa*lap + penalty*adjoint(div(x))

    src = np.zeros((size,size,size,3))
    src[0,0,0,0] = 1.
    rhs = adjoint(src)
    field = np.zeros_like(rhs)
    res = rhs.copy()
    direction = res.copy()
    for step in range(400):
        response = stiffness(direction)
        norm = np.sum(res**2)
        alpha = norm / np.sum(direction*response)
        field += alpha*direction
        res -= alpha*response
        newnorm = np.sum(res**2)
        if newnorm < 1e-25:
            break
        direction = res + newnorm/norm*direction
    else:
        raise ArithmeticError("static solve did not converge")
    readout = div(field)
    maxerr = max(np.max(abs(readout[:,:,:,i]-propagator(size,i,0,kappa,penalty)))
                 for i in range(3))
    assert maxerr < 1e-12
    assert abs(np.sum(field*stiffness(field)) - np.sum(src*readout)) < 1e-12
    return dict(box=size, source_x_receiver_y_at_2_2_0=float(readout[2,2,0,1]),
                source_x_receiver_x_at_origin=float(readout[0,0,0,0]),
                agreement_all_ports_better_than=1e-12)


def calculate():
    kappa, penalty = parameters()
    # Rotationally independent contact terms do not enter the crossed ports.
    sizes = (64,128,192)
    points = ((3,3,0),(6,6,0),(9,9,0),(6,-6,0),(6,0,0))
    finite = {}
    for size in sizes:
        grid = propagator(size,1,0,kappa,penalty)
        finite[str(size)] = [float(grid[r]) for r in points]
        assert abs(grid[6,6,0]+grid[6,-6,0]) < 1e-14
        assert abs(grid[6,0,0]) < 1e-14
        assert abs(np.sum(grid)) < 1e-12
    cont = [continuum(r,1,0,kappa,penalty) for r in points]
    asympt = [finite["192"][i]/cont[i] for i in range(3)]
    assert abs(asympt[-1]-1) < .10
    return dict(parameters={"kappa":kappa, "lambda":penalty},
                continuum_transverse=1/(2*kappa+penalty),
                continuum_longitudinal=2/(3*kappa+2*penalty),
                probe_offsets=points, probe_axes=["source x","receiver y"],
                finite_static_cross_susceptibilities=finite,
                continuum_noncontact=cont, ratios_box192_first_three=asympt,
                direct_real_space=cg_real_space(kappa,penalty))


def normalized(x):
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [normalized(v) for v in x]
    if isinstance(x,float):
        return 0. if abs(x)<1e-15 else float(f"{x:.10g}")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = normalized(calculate())
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3653 independent mismatch")
        print("3653 independent OK")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")

