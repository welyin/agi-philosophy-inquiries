"""Two paid one-quantum contacts; no separate preparation of the middle shell."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def pulse(unit_a, unit_b, size):
    # exp[-i*pi/2 (|a><b| + |b><a|)] with orthogonal channels at equal total energy
    h = np.outer(unit_a, unit_b.conj()) + np.outer(unit_b, unit_a.conj())
    return np.eye(size)-1j*h-h@h


def model(mid):
    low, high = 2, 8
    total = low + mid + high
    basis = np.eye(total)
    e0 = basis[0]
    x = basis[low]
    y = (basis[low]+basis[low+1])/math.sqrt(2)
    e2 = basis[low+mid]
    probe = np.eye(2)
    bit0,bit1=probe[0],probe[1]
    join=np.kron
    # Expand A on probe 1 and B on probe 2, leaving the unused probe alone.
    add_a = np.eye(4*total,dtype=complex)
    add_b = np.eye(4*total,dtype=complex)
    for spectator in probe:
        ax = join(join(e0,bit1),spectator)
        bx = join(join(x,bit0),spectator)
        ay = join(join(y,spectator),bit1)
        by = join(join(e2,spectator),bit0)
        add_a += pulse(ax,bx,4*total)-np.eye(4*total)
        add_b += pulse(ay,by,4*total)-np.eye(4*total)
    levels = [0]*low+[1]*mid+[2]*high
    energies = np.array([s+i+j for s in levels for i in (0,1) for j in (0,1)])
    assert np.linalg.norm((energies[:,None]-energies)*add_a)<1e-13
    assert np.linalg.norm((energies[:,None]-energies)*add_b)<1e-13
    for step in (add_a,add_b):
        assert np.allclose(step.conj().T@step,np.eye(4*total))
    # Endpoints: source is uniform low with both full, or uniform high with both empty.
    lo = [4*i+3 for i in range(low)]
    hi = [4*i for i in range(low+mid,total)]
    m01 = [4*i+1 for i in range(low,low+mid)]
    m10 = [4*i+1 for i in range(low,low+mid)]
    # After first reversed B, probe 1 is empty, probe 2 full: binary '01' again.
    def trans(u, source, target):
        return float(np.sum(abs(u[np.ix_(target,source)])**2)/len(source))
    f = trans(add_a,lo,m01)
    r = trans(add_b.conj().T,hi,m10)
    cycle=np.roll(np.eye(mid),1,axis=0)
    forward, reverse=[],[]
    for k in range(15):
        v=np.eye(total)
        v[low:low+mid,low:low+mid]=np.linalg.matrix_power(cycle,k)
        total_u=add_b@join(v,np.eye(4))@add_a
        forward.append(trans(total_u,lo,hi))
        reverse.append(trans(total_u.conj().T,hi,lo))
    twice_f,twice_r=np.mean(forward),np.mean(reverse)
    assert abs(f-.5)<1e-12 and abs(r-.125)<1e-12
    assert abs(forward[0]-.25)<1e-12 and abs(reverse[0]-.0625)<1e-12
    assert abs(twice_f/(f*r)-high/mid)<1e-12
    assert abs(twice_r/(f*r)-low/mid)<1e-12
    estimator=twice_f*twice_r/(f*r)**2
    assert abs(estimator-low*high/mid**2)<1e-12
    return {"shell_dimensions":[low,mid,high],"endpoint_first_forward_reverse":[f,r],
            "unmixed_double_forward_reverse":[forward[0],reverse[0]],
            "mixed_double_forward_reverse":[twice_f,twice_r],
            "shell_second_difference_in_kB_units":math.log(estimator),
            "joint_ratio_full_rotation":estimator,
            "bias_without_midpoint_mix":math.log(forward[0]*reverse[0]/(f*r)**2)-math.log(estimator)}


def tidy(x):
    if isinstance(x,float): return round(x,11) or 0.0
    if isinstance(x,dict): return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list): return [tidy(v) for v in x]
    return x


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    opt=ap.parse_args()
    result={"steady_energy_gap":1,"uniform_independent_midpoint_control_choices":15,
            "candidates":[model(3),model(5)],
            "worst_log_curvature_error_if_alignment_relative_error_0p05":-2*math.log(.95)}
    raw=(json.dumps(tidy(result),indent=2,sort_keys=True)+"\n").encode()
    target=Path(__file__).with_name("independent_results.json")
    if opt.check:
        if target.read_bytes()!=raw: raise SystemExit("stored results differ")
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
