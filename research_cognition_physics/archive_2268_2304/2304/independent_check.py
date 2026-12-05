"""Detuned four-state Koski circuit: modulo heat and a sharp two-message test."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


E = 1.602176634e-19
KB = 1.380649e-23
J = KB * .350
ES = KB * 1.7
ED = KB * .810
TEMP = .070
VOLTAGE = 20e-6
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]


def build(ng, Ng):
    """Heat is that of the entire box channel. Identical L/R links stay distinct."""
    energies = [ES*(n-ng)**2 + ED*(N-Ng)**2 + 2*J*(n-ng)*(N-Ng) for n,N in STATES]
    rates = []
    for x,(n,N) in enumerate(STATES):
        for label, mu, resistance in (('L',E*VOLTAGE/2,580e3),
                                      ('R',-E*VOLTAGE/2,580e3),('D',0.,43e3)):
            y = STATES.index((n,1-N) if label=='D' else (1-n,N))
            new_n, new_N = STATES[y]
            energy = energies[y] - energies[x] - mu*(new_n-n)
            ratio = energy / (KB*TEMP)
            rate = KB*TEMP/(E*E*resistance) * (ratio/math.expm1(ratio) if ratio else 1.)
            q = -energy/J if label=='D' else 0.
            rates.append((x,y,rate,q,new_N-N,n*abs(new_N-N)))
    return rates


def generator(edges, theta=0., audit_parity=False):
    A = np.zeros((4,4),complex)
    for x,y,rate,heat,_,count in edges:
        parity = (-1)**count if audit_parity else 1
        A[y,x] += rate*parity*np.exp(1j*theta*heat)
        A[x,x] -= rate
    return A


def transition(A, seconds):
    """Uniformization on a short slice and repeated squaring, including a complex heat field."""
    lam = max(-A.diagonal().real)
    scale = max(0,math.ceil(math.log2(lam*seconds / 2)))
    mean = lam*seconds/2**scale
    B = np.eye(4) + A/lam
    term = np.eye(4,dtype=complex)
    total = term.copy()
    for k in range(1,60):
        term = (mean/k)*(B @ term)
        total += term
        if np.max(abs(term)) < 1e-17:
            break
    else:
        raise ArithmeticError("short-slice sum did not converge")
    total *= math.exp(-mean)
    for _ in range(scale):
        total = total @ total
    return total


def stationary(edges):
    mat = generator(edges).real
    mat /= max(-mat.diagonal())
    mat[-1] = 1.
    p = np.linalg.solve(mat, [0.,0.,0.,1.])
    assert min(p) > 0 and np.linalg.norm(generator(edges) @ p, ord=1)/1e10 < 1e-14
    return p


def two_messages(weights, phases):
    z = weights * phases
    # Seven nonempty-subset cases plus the constant output; swaps of names are redundant.
    return .5 * (1 + max(
        abs(sum(z[i] for i in range(3) if mask & 2**i))
        + abs(sum(z[i] for i in range(3) if not mask & 2**i)) for mask in range(8)))


def run_gate(ng, Ng, seconds):
    edges = build(ng,Ng)
    p = stationary(edges)
    b = (ED*(1-2*Ng)-2*J*ng)/J
    for x,y,rate,heat,change,count in edges:
        n = STATES[x][0]
        assert abs(heat + b*change + 2*n*change) < 3e-15
    cycle = [0,1,3,2,0]
    loop_heat = sum(next(row[3] for row in edges if row[:2]==(x,y))
                    for x,y in zip(cycle,cycle[1:]))
    assert abs(loop_heat-2) < 1e-14
    joint = transition(generator(edges),seconds).real * p
    assert np.allclose(joint.sum(axis=0),p,atol=2e-13,rtol=0)
    dN = np.array([[N1-N0 for _,N0 in STATES] for _,N1 in STATES])
    probabilities = np.array([joint[dN==v].sum() for v in (0,1,-1)])
    p0,up,down = probabilities
    assert abs(up-down) < 2e-13
    phases = np.exp(-1j*math.pi*b*np.array([0,1,-1]))
    pi_joint = transition(generator(edges,math.pi),seconds)*p
    assert np.max(abs(pi_joint-joint*np.exp(-1j*math.pi*b*dN))) < 3e-13
    flag_fidelity = two_messages(probabilities, phases)
    c = math.cos(math.pi*b)
    analytic_f2 = .5 * (1+max(p0+2*up*abs(c),up+math.sqrt(p0**2+up**2+2*p0*up*c)))
    assert abs(analytic_f2-flag_fidelity)<3e-13
    half = transition(generator(edges,math.pi/2),seconds)*p
    audited = transition(generator(edges,math.pi/2,True),seconds)*p
    assert np.max(abs(audited-joint*np.exp(-1j*math.pi/2*b*dN))) < 3e-13
    return dict(box_gate=Ng, b_over_J=b, sample_window_ns=seconds*1e9,
                stationary=p.tolist(), same_up_down=probabilities.tolist(),
                pi_original_without_flags=.5*(1+abs(sum(probabilities*phases))),
                pi_equality_flag=.5*(1+p0+2*up*abs(c)), pi_best_one_classical_bit=flag_fidelity,
                pi_three_displacements=1., half_pi_all_four_state_endpoints=.5*(1+abs(half).sum()),
                half_pi_with_parity_and_box_displacement=1.,
                oriented_loop_heat_in_J=loop_heat)


def rounded(v):
    if isinstance(v,dict): return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list): return [rounded(x) for x in v]
    if isinstance(v,(float,np.floating)): return round(float(v),10)+0.0
    return v


def main():
    cfg = [(.5,.5), (.5,.5-J/(4*ED))]
    results = [run_gate(ng,Ng,t*1e-9) for ng,Ng in cfg for t in (10,100)]
    assert abs(results[1]["pi_equality_flag"]-1.)<2e-13
    assert results[-1]["pi_equality_flag"]<results[-1]["pi_best_one_classical_bit"]<1
    output=rounded(dict(primary="https://doi.org/10.1103/PhysRevLett.115.260602",
                        units=dict(J_over_kB_K=.350,ED_over_kB_K=.810,ES_over_kB_K=1.7,
                                   diagnostic_T_K=TEMP,symmetric_bias_microV=20,
                                   resistances_s_d_kohm=[580,43]),
                        gates_and_sampling=results,
                        detuned_strict_heat_error_threshold_J=.25,
                        detuned_strict_heat_error_threshold_micro_eV=1e6*J/(4*E),
                        stationary_memory_not_an_experimental_fit=True))
    raw=(json.dumps(output,indent=2,sort_keys=True)+"\n").encode()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    target=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if raw != target.read_bytes(): raise SystemExit("replay differs")
    else: target.write_bytes(raw)
    print("2304 independent",hashlib.sha256(raw).hexdigest()[:12])


if __name__=='__main__':
    main()
