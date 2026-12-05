"""Finite-width inversion and addressability on three always-running exchange rails."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def coupling(i,j):
    op = np.zeros((3,3))
    op[i,j] = op[j,i] = 1.
    return op


AB = coupling(0,1)
AE = coupling(0,2)
BE = coupling(1,2)
FREE = 2*math.pi
SIDE = math.pi/math.sqrt(2)
WIDTH = 2*SIDE+math.pi


def advance(op,t):
    rates,vectors = np.linalg.eigh(op)
    return (vectors*np.exp(-1j*rates*t))@vectors.conj().T


def pulses(enabled):
    order = [(True,SIDE),(False,math.pi),(True,SIDE)]
    if not enabled:
        order = [(True,SIDE),(True,SIDE),(False,math.pi)]
    return order


def sequence(s,enabled,drift=0.,actuator=0.):
    order = [(False,s),*pulses(enabled),(False,FREE-s),*pulses(enabled)]
    assert abs(sum(t for _,t in order)-(FREE+2*WIDTH))<1.e-13
    U = np.eye(3)
    for switched,t in order:
        op = (1+drift)*AB + ((1+actuator)*AE if switched else 0.)
        U = advance(op,t)@U
    return U


def tidy(x):
    return float(f"{x:.8g}") if abs(x)>1.e-13 else 0.


def pair_test():
    # Two laboratories and an untouched partner with a coherent nonproduct input.
    v = np.zeros((3,3,2),complex)
    v[0,0,1],v[0,1,0],v[1,1,1] = 0.5,0.5j,math.sqrt(0.5)
    a,b = 1.254,-0.872
    left = sequence((a+FREE)/2,True)
    right = sequence((b+FREE)/2,True)
    # Local binary selection at two scheduled shared slots.
    V = np.kron(sequence((b+FREE)/2,False)@left, right@sequence((a+FREE)/2,False))
    W = np.kron(advance(AB,a),advance(AB,b))
    assert np.linalg.norm((V-W)@v.reshape(9,2))<1.e-13
    singlet = np.zeros((3,3),complex)
    singlet[0,1],singlet[1,0] = 1/math.sqrt(2),-1/math.sqrt(2)
    assert abs(np.vdot(singlet,left@singlet@left.T)-1)<1.e-13
    assert abs(np.vdot(singlet,advance(AB,math.pi/2)@singlet))<1.e-13
    return dict(independent_angles=[a,b],scheduled_slots=2,
                identical_control_singlet_overlap_squared=1.,
                one_sided_target_overlap_squared=0.)


def parking_test():
    # Order a,b,e,d. Target memory uses the order d,e.
    links = np.zeros((3,4,4))
    for m,(i,j) in zip(links,[(0,1),(0,2),(1,3)]):
        m[i,j] = m[j,i] = 1.
    F = advance(links[0]+links[1],SIDE)
    P = advance(links[0]+links[2],SIDE)
    out,back = P@F,F@P
    assert np.allclose(out[:,:2],np.eye(4)[:,[3,2]]@np.diag([1,-1]))
    assert np.allclose(back@out,np.eye(4))
    # A fixed storage gate while AB remains active, followed by a service call.
    generator = np.zeros((4,4))
    generator[3,2] = generator[2,3] = 1.
    stored = advance(links[0]+generator,math.pi/4)
    angle = 0.753
    service = np.eye(4,dtype=complex)
    service[:3,:3] = sequence((FREE-angle)/2,True)
    whole = out@service@back@stored
    target = advance(generator, math.pi/4+angle)
    assert np.linalg.norm((whole-target)[:,[3,2]],ord=2)<1.e-13
    return dict(storage_order=["d","e"],activation_angle=angle,
                storage_angle_pi_units=0.25,activation_extra_time=tidy(4*SIDE))


def run():
    F = advance(AB+AE,SIDE)
    B = advance(AB,math.pi)
    assert np.linalg.norm(F+np.eye(3)[[0,2,1]])<1.e-13
    assert np.linalg.norm(F@B@F-np.diag([-1,1,-1]))<1.e-13
    assert np.linalg.norm(B@F@F-np.diag([-1,-1,1]))<1.e-13
    bad = abs(advance(AB+BE,math.pi)[2,0])**2
    assert abs(bad-(1-math.cos(math.pi*math.sqrt(2)))**2/4)<1.e-13
    results = []
    s_grid = np.linspace(0.,FREE,301)
    for enabled in (False,True):
        max_leak, max_error = 0.,0.
        drift,actuator = -0.0004,0.0008
        bound = FREE/1024*enabled+(FREE+2*WIDTH)*abs(drift)+4*SIDE*abs(actuator)
        for s in s_grid:
            expected = advance(AB,2*s-FREE if enabled else 0.)
            assert np.linalg.norm(sequence(s,enabled)-expected)<1.e-13
            rounded = np.rint(s*1024/FREE)*FREE/1024
            actual = sequence(rounded,enabled,drift,actuator)
            # Operator norm on both input columns includes the initially vacant rail.
            max_error = max(max_error,np.linalg.norm((actual-expected)[:,:2],ord=2))
            max_leak = max(max_leak,np.linalg.norm(actual[2,:2])**2)
        assert max_error<=bound and max_leak<=max_error**2
        results.append(dict(enabled=enabled,sampled_maximum_operator_error=tidy(max_error),
                            sampled_maximum_leakage=tidy(max_leak),full_interval_bound=tidy(bound)))
    return dict(round=2679,absolute_tolerance=1.e-13,unit_rate_width=tidy(WIDTH),
                unit_rate_slot=tidy(FREE+2*WIDTH),naive_fixed_pulse_leakage=tidy(bad),
                grid_size=len(s_grid),trigger_steps=1024,relative_drift=drift,
                relative_second_actuator_error=actuator,precision=results,
                independence=pair_test(),parking=parking_test())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = run()
    payload = json.dumps(result,indent=2)+"\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf8"))!=result:
            raise SystemExit("2679 independent results differ")
    else:
        path.write_text(payload,encoding="utf8")
    print("2679 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
