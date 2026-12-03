"""Finite energy reference used by successive exact measurements of the same spin scalar."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


RESULTS = Path(__file__).with_name("independent_results.json")
P, Q = 2/27, 25/27
AMP = np.sqrt([P, Q])


def num(value):
    return float(f"{float(value):.11g}")


def success_matrix(size, step):
    """Output is always measured pair a; a,m and b,m-1 have the same energy."""
    op = np.zeros((size, 2*size))
    for level in range(step, size):
        op[level,level] = AMP[0]
        op[level,size+level-1] = AMP[1]
    h_in = np.diag(np.r_[np.arange(size), 1+np.arange(size)])
    assert np.max(np.abs(np.diag(np.arange(size)) @ op - op @ h_in)) < 1e-14
    assert np.linalg.norm(op, ord=2) < 1+1e-13
    return op


def sequential(size, copies):
    ops = [success_matrix(size, j) for j in range(1, copies+1)]
    inputs = list(itertools.product((0,1), repeat=copies))
    full = np.zeros((size,len(inputs)))
    clock = np.ones(size)/math.sqrt(size)
    target = []
    for col, bits in enumerate(inputs):
        state = clock.copy()
        for op, bit in zip(ops, bits):
            state = op[:,bit*size:(1+bit)*size] @ state
        full[:,col] = state
        target.append(np.prod([AMP[bit] for bit in bits]))
    target = np.array(target)
    coeff = max(0, 1-copies/size)
    assert np.allclose(full.T @ full, coeff*np.outer(target,target), atol=2e-14)
    if copies < size:
        returned = np.r_[np.zeros(copies), np.ones(size-copies)/math.sqrt(size-copies)]
        assert np.max(np.abs(full - math.sqrt(coeff)*np.outer(returned,target))) < 2e-14
        assert abs(abs(clock @ returned)**2 - coeff) < 2e-14
        assert abs(returned @ (np.arange(size)*returned)-(size+copies-1)/2) < 2e-14
    return full


def analytic_visibility():
    rng = np.random.default_rng(2372)
    n_checks = 0
    for r, vis in itertools.product((.1,.5,.9), (0,.38,.999,1)):
        # In basis a0,a1,b0,b1 only the central two states share energy.
        for _ in range(15):
            z = rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2))
            mid = z.conj().T @ z
            mid /= 1+np.linalg.norm(mid,ord=2)
            u, v = rng.random(2)
            f00 = (1-r)*u + r*mid[0,0].real
            f11 = r*v + (1-r)*mid[1,1].real
            f01 = vis*math.sqrt(r*(1-r))*mid[0,1]
            assert abs(f01) <= vis*math.sqrt(f00*f11) + 1e-13
            n_checks += 1
        row = np.array([math.sqrt(P/r),math.sqrt(Q/(1-r))])
        row /= np.linalg.norm(row)
        f00, f11 = r*row[0]**2, (1-r)*row[1]**2
        f01 = vis*math.sqrt(r*(1-r))*row[0]*row[1]
        assert abs(f01-vis*math.sqrt(f00*f11)) < 1e-13
        assert abs(f00/f11-P/Q) < 1e-13
    return n_checks


def shaped_ladder(amplitudes, copies):
    """Compare prompt sequential Kraus operators with the joint energy-shell bound."""
    amps = np.asarray(amplitudes, dtype=complex)
    amps = amps/np.linalg.norm(amps)
    orig = amps.copy()
    n = len(amps)
    population = abs(amps)**2
    states = [orig]
    for _ in range(copies):
        step = np.zeros((n,2*n),dtype=complex)
        nxt = np.zeros(n)
        for m in range(1,n):
            if abs(amps[m]) == 0 or abs(amps[m-1]) == 0:
                continue
            w = 1/(P/abs(amps[m])**2 + Q/abs(amps[m-1])**2)
            nxt[m] = math.sqrt(w)
            step[m,m] = nxt[m]*AMP[0]/amps[m]
            step[m,n+m-1] = nxt[m]*AMP[1]/amps[m-1]
        assert np.linalg.norm(step,ord=2) < 1+1e-13
        states = [step[:,bit*n:(bit+1)*n] @ state for state in states for bit in range(2)]
        amps = nxt
    direct = 0.
    for m in range(copies,n):
        if any(population[m-j] == 0 for j in range(copies+1)):
            continue
        direct += 1/sum(math.comb(copies,j)*P**(copies-j)*Q**j/population[m-j]
                        for j in range(copies+1))
    target = np.array([math.prod(AMP[bit] for bit in bits)
                       for bits in itertools.product((0,1), repeat=copies)])
    full = np.stack(states,axis=1)
    assert abs(np.dot(amps,amps) - direct)<1e-13
    assert np.max(abs(full.conj().T @ full - direct*np.outer(target,target)))<1e-13
    return num(direct)


def run():
    trials = {}
    for size in (2,3,4,6):
        for copies in range(1, min(size, 5)+1):
            full = sequential(size,copies)
            trials[f"N{size}_k{copies}"] = num(np.linalg.norm(full, ord=2)**2)
    full = sequential(3,2)
    # Untouched, energy-degenerate old partner coherently flags all-a and all-b.
    partner_vector = full[:,[0,-1]]/math.sqrt(2)
    old_rho = partner_vector.T @ partner_vector
    rate = np.trace(old_rho)
    x = (old_rho[0,1]+old_rho[1,0])/rate
    assert abs(rate-629/4374)<1e-14 and abs(x-100/629)<1e-14
    vis_trials = analytic_visibility()
    phase_profile = np.exp(1j*np.arange(6)**2*.31)
    shaped = {}
    for tag, weights in (("nonuniform", [1,2,4,8,3,2]), ("missing_level", [1,1,0,2,3,4])):
        shaped[tag] = [shaped_ladder(np.sqrt(weights)*phase_profile,k) for k in range(1,6)]
    # Original pulse endpoints: test scalar and rank-2 contributions separately.
    for t in (0, .8, 1, -1, 1j):
        for eig, expected in ((2/3, (5+4*np.real(t))/243),
                              (-1/3, (2-2*np.real(t))/243)):
            observed = (1/9+eig**2+2*np.real(t)*eig/3)/27
            assert abs(observed-expected)<1e-14
    return {"pointer_scalar_squared_components":[num(P),num(Q)],
            "ancilla_visibility_checks":vis_trials, "uniform_ref_all_success_scale":trials,
            "known_complex_reference_sequential_equals_joint_N6_k1_to5":shaped,
            "success_on_N3_two_joint_Bell_branches":num(rate),
            "conditional_old_partner_X_on_N3_two":num(x),
            "N3_two_returned_clock_energy_gain_in_gap_units":1,
            "N3_two_pure_clock_return_fidelity":num(1/3),
            "N2_balanced_any_exact_success_return_fidelity_ceiling":.5,
            "N2_two_exact_successes_with_one_reference":0,
            "N3_two_aligned_business_probability_other_preparations_ready":num((2/27)**2/3),
            "reference": "one uniform coherent ladder of N levels, all other auxiliaries stationary",
            "denominator": "already written independent pointers and independently ready two-copy programs"}


if __name__ == "__main__":
    data = (json.dumps(run(), indent=2) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == data
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
