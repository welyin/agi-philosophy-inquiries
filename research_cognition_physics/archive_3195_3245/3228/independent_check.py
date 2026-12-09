"""Hard-core particles: separate bond-mode transfer, actual pair binding and receiver work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
J, EPS, U, RECEIVER_G = 1.0, 40.0, 32.0, 0.2
A, B = math.sqrt(3)*J, 2*J


def hamiltonian(number, join):
    masks = [s for s in range(16) if s.bit_count() == number]
    h = np.zeros((len(masks),len(masks)))
    for i, s in enumerate(masks):
        h[i,i] = EPS*number
        for edge, coupling in enumerate((A,B,A)):
            if edge == 1 and not join:
                continue
            left = s >> edge & 1
            right = s >> (edge+1) & 1
            h[i,i] -= U*left*right
            if left != right:
                h[i,masks.index(s^(3<<edge))] = coupling
    return h, masks


def evolve(h, t):
    vals, u = np.linalg.eigh(h)
    return (u*np.exp(-1j*vals*t)) @ u.T


def switch_work(state, closed, joined):
    return np.vdot(state,(closed-joined)@state).real


def receiver_states():
    energies = np.array([EPS+A,EPS-A])
    modes = np.array([[1,1],[1,-1]])/math.sqrt(2)
    # Single-excitation block, physical right dimer and two independent detector ports.
    bare = np.zeros((4,4))
    bare[:2,:2] = [[EPS,A],[A,EPS]]
    bare[2:,2:] = np.diag(energies)
    exchange = np.zeros((4,4))
    exchange[:2,2:] = RECEIVER_G*modes
    exchange[2:,:2] = exchange[:2,2:].T
    assert np.max(abs(bare@exchange-exchange@bare))<1e-13
    cap = evolve(bare+exchange,math.pi/(2*RECEIVER_G))
    right = cap[2:,:2]@modes
    desired = -1j*np.diag(np.exp(-1j*energies*math.pi/(2*RECEIVER_G)))
    assert np.max(abs(right-desired))<2e-12
    return energies


def evaluate():
    t1 = math.pi/(2*J)
    open1,masks = hamiltonian(1, True)
    closed1,_ = hamiltonian(1, False)
    u1 = evolve(open1,t1)
    target = 1j*np.exp(-1j*EPS*t1)*np.fliplr(np.eye(4))
    assert np.max(abs(u1-target))<1e-12
    modes = np.zeros((4,2))
    modes[:2] = [[1,1],[1,-1]]
    modes /= math.sqrt(2)
    at_half = evolve(open1,t1/2)@modes
    premature = [switch_work(v,closed1,open1) for v in at_half.T]
    assert all(abs(switch_work(v,closed1,open1))<1e-12 for v in (u1@modes).T)
    energies = receiver_states()
    conditional_thermal = {str(beta): {"upper_fraction": 1/(1+math.exp(beta*2*A)),
                                        "inferred_energy": EPS-A*math.tanh(beta*A)}
                           for beta in (0.25,0.75)}

    joined, masks = hamiltonian(2, True)
    closed,_ = hamiltonian(2, False)
    adjacent = [masks.index(m) for m in (3,6,12)]
    separated = [i for i in range(6) if i not in adjacent]
    h_as = joined[np.ix_(adjacent,separated)]
    second = -h_as@h_as.T/U
    expected = -(J**2/U)*np.array([[4,2*math.sqrt(3),0],
                                    [2*math.sqrt(3),6,2*math.sqrt(3)],
                                    [0,2*math.sqrt(3),4]])
    assert np.allclose(second,expected)
    t2 = math.pi*U/(5*J**2)
    state = evolve(joined,t2)[:,adjacent[0]]
    full = abs(state[adjacent[-1]])**2
    leading = abs(evolve(second,t2)[-1,0])**2
    work = switch_work(state,closed,joined)
    energy_pair = 2*EPS-U
    final_closed = np.vdot(state,closed@state).real
    assert abs(final_closed-(energy_pair+work))<1e-10
    read_gap = energy_pair-energies[0]
    # One hard-core excitation removed symmetrically from the right pair to a detector.
    # In the two-dimensional symmetry block, [|11,g>, |+,e>] are the only coupled states.
    cap2 = np.array([[energy_pair,RECEIVER_G],[RECEIVER_G,energies[0]+read_gap]])
    capture = abs(evolve(cap2,math.pi/(2*RECEIVER_G))[1,0])**2
    assert np.isclose(capture,1)
    wrong_detuning = energies[0]+energies[0]-energy_pair
    wrong_upper = 4*RECEIVER_G**2/(4*RECEIVER_G**2+wrong_detuning**2)
    return {"units":"J=hbar=1", "single_dimer_energies":energies.tolist(),
            "single_mirror_time":t1, "capture_time":math.pi/(2*RECEIVER_G),
            "single_particle_switch_off_work_at_half_mirror_plus_minus":premature,
            "thermal_one_particle_conditioned":conditional_thermal,
            "pair_energy":energy_pair,"binding_below_two_separate_lower_modes":2*energies[1]-energy_pair,
            "pair_time_from_second_order":t2,"second_order_pair_arrival":leading,
            "actual_pair_arrival":full,"all_adjacent_pair_probability_at_stop":sum(abs(state[adjacent])**2),
            "pair_switch_off_work":work,"energy_after_stop":final_closed,
            "removal_line_final_bonding_antibonding_order_plus_minus":(energy_pair-energies).tolist(),
            "joint_right_pair_delivery_then_removal":full*capture,
            "reusing_upper_vacuum_line_max_conditional_pair_read_probability":wrong_upper}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    def clean(x):
        if isinstance(x,dict):
            return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):
            return [clean(y) for y in x]
        return round(float(x),9) if isinstance(x,(float,np.floating)) else x
    result = clean(evaluate())
    path = HERE/"independent_results.json"
    if opt.check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
        print("3228 coherent energy capture, interacting bound pair and switch work OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
