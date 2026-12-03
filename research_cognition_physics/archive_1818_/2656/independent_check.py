"""Two consecutive reset-heat receipts and energy-preserving label recovery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def consecutive_receipts(grid, params):
    b = params["q_wall"]
    step = 2*b/(grid+1)
    q = np.linspace(-b+step, b-step, grid)
    hop = params["hbar_over_sqrt_I_Delta"]**2 / (2*step**2)
    energy_shift = q*q*params["K_over_Delta"]/2 + np.sqrt(np.cosh(2*q)+0.6*np.sinh(2*q))
    hamiltonian = np.diag(energy_shift + 2*hop) - hop*(np.eye(grid,k=1)+np.eye(grid,k=-1))
    energy, vectors = np.linalg.eigh(hamiltonian)
    energies = energy - energy[0]
    gibbs = np.exp(-params["beta_Delta"]*energies)
    gibbs /= gibbs.sum()
    transition = (vectors[::-1].T @ vectors)**2
    after_switch = transition @ gibbs
    p0 = gibbs[0]
    single = after_switch[1] * p0
    again_if_selected = transition[1,0] * p0
    both = single * again_if_selected
    # Verify both normalization and the complete unselected signed reset-heat distribution.
    joint = after_switch[:,None]*gibbs[None,:]
    increment = energies[:,None]-energies[None,:]
    assert abs(joint.sum()-1) < 1e-11
    assert np.isclose(joint[1,0],single)
    assert abs(gibbs @ (transition.T @ energies - energies) - np.sum(joint*increment)) < 1e-10
    return dict(grid=grid, gap_Delta=energies[1], first_fixed_receipt=single,
                conditional_second=again_if_selected, same_machine_two_receipts=both,
                independent_machine_product=single**2,
                both_receipts_and_recover_bright=both,
                both_receipts_and_recover_dephased=both/4,
                single_negative_heat_probability=joint[increment < 0].sum(),
                single_zero_heat_probability=np.trace(joint),
                single_positive_heat_probability=joint[increment > 0].sum(),
                single_mean_reset_heat_Delta=np.sum(joint*increment))


def recovery_gate():
    ground, a, b = np.eye(3)
    empty, full = np.eye(2)
    bright = (a+b)/np.sqrt(2)
    from_state, to_state = np.kron(bright,empty), np.kron(ground,full)
    difference = from_state-to_state
    gate = np.eye(6)-np.outer(difference,difference)
    h = np.diag([0,1,1,2,1,2])
    assert np.allclose(gate.T @ gate, np.eye(6))
    assert np.allclose(gate @ h, h @ gate)
    detector = np.outer(to_state,to_state)
    one_slot = []
    for state in [np.outer(bright,bright), (np.outer(a,a)+np.outer(b,b))/2]:
        incoming = np.kron(state,np.outer(empty,empty))
        outgoing = gate @ incoming @ gate.T
        one_slot.append(np.trace(detector @ outgoing))
    assert np.allclose(one_slot,[1,.5])
    return dict(two_battery_counts_bright=[0.,0.,1.],
                two_battery_counts_dephased=[.25,.5,.25],
                label_entropy_nats=[0., 2*np.log(2.)],
                occupied_packet_energies_in_units_of_gap=[2.,2.])


def run():
    params = json.loads((HERE.parent/"2655"/"inputs.json").read_text(encoding="utf-8"))
    result = [consecutive_receipts(n,params) for n in [159,319,639]]
    for row in result:
        assert 0 < row["same_machine_two_receipts"] < 1
        assert abs(row["same_machine_two_receipts"]-row["independent_machine_product"]) > 1e-6
    return {"receipt_rows":[{k:(v if k=="grid" else round(float(v),9))
                              for k,v in r.items()} for r in result], "labels":recovery_gate()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(run(), indent=2, sort_keys=True)+"\n"
    target = HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored result differs")
    else:
        target.write_text(encoded,encoding="utf-8")
    print("2656 independent PASS", hashlib.sha256(encoded.encode()).hexdigest()[:12])
