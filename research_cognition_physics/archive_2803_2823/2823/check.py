"""Charge-respecting, reversible delivery of a five-slot color word."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def singlet_routes():
    eps = np.zeros((3, 3, 3))
    for perm in permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i+1,3))
        eps[perm] = (-1)**inversions
    colors = np.indices((3,)*5).reshape(5,-1)
    return np.array([(-1)**i * (colors[i] == colors[4]) *
                     eps[tuple(colors[j] for j in range(4) if i != j)] / np.sqrt(18)
                     for i in range(4)])


def main():
    rows = singlet_routes()
    np.testing.assert_allclose(rows@rows.T, 4*np.eye(4)/3-np.ones((4,4))/3)
    assert np.linalg.norm(rows.sum(axis=0)) < 1e-12
    routes = [i for i,q in enumerate(data["charges_in_thirds"][:4])
              if q+data["charges_in_thirds"][-1] == 0]
    assert routes == [0,1,3]
    pre = rows[routes]/np.sqrt(3)
    eig, vec = np.linalg.eigh(pre@pre.T)
    attenuator = (vec * (np.sqrt(eig.min()/eig))) @ vec.T
    forward = attenuator@pre
    transfer = forward/np.sqrt(eig.min())
    np.testing.assert_allclose(transfer@transfer.T,np.eye(3),atol=1e-13)
    missing = rows[2]
    strong = rows[0]-rows[1]
    strong /= np.linalg.norm(strong)
    weak_p, strong_p = [np.linalg.norm(pre@w)**2 for w in (missing,strong)]
    high_phase = (missing+1j*strong)/np.sqrt(2)
    low_phase = high_phase.conj()
    assert abs(np.vdot(high_phase,low_phase)) < 1e-13
    np.testing.assert_allclose(np.abs(pre@high_phase)**2,np.abs(pre@low_phase)**2)
    analyzer = transfer@high_phase
    hit = abs(np.vdot(analyzer,forward@high_phase))**2
    miss = abs(np.vdot(analyzer,forward@low_phase))**2
    # Columns are three inaccessible reference states. Tensoring the emitted
    # spin with an additional qubit uses exactly the same map on every column.
    entangled = transfer.T/np.sqrt(3)
    received = forward@entangled
    returned = forward.T@received
    p = float(np.vdot(received,received).real)
    roundtrip = float(np.vdot(returned,returned).real)
    fidelity = float(abs(np.vdot(entangled,returned))**2 / roundtrip)
    assert abs(p-1/9)<1e-13 and abs(roundtrip-1/81)<1e-13 and abs(fidelity-1)<1e-13
    stocks = data["trap_energies"]
    bank = [data["work_initial"]]
    bank.append(bank[-1]+round((stocks[0]+stocks[-1])/data["work_gap"]))
    bank.append(bank[-1]+round((data["intermediate_ud_energy"]+stocks[0]
                               -data["h_plus_dressed_energy"])/data["work_gap"]))
    assert set(bank) <= set(data["work_rungs"])
    assert sum(data["charges_in_thirds"]) == data["new_receiver_charge_in_thirds"]
    assert abs(sum(stocks)+bank[0]*.8-data["h_plus_dressed_energy"]-bank[-1]*.8)<1e-13
    old = json.loads((HERE/data["old_thermal_histories"]).read_text(encoding="utf-8"))
    gaps = {row["history"]: (1-2*row["flag"])*(hit-miss) for row in old["cases"]}
    result = {
        "neutral_pair_removal_one_based_routes": [i+1 for i in routes],
        "allowed_gram_eigenvalues": (3*eig).tolist(),
        "unfiltered_missing_route_and_difference_success": [weak_p,strong_p],
        "uniform_success": p, "forward_and_return_success": roundtrip,
        "conditional_roundtrip_entanglement_fidelity": fidelity,
        "old_thermal_joint_phase_contrasts": gaps,
        "worst_phase_contrast_after_two_errors": min(gaps.values())-2*data["per_joint_trial_probability_error"],
        "centered_bank_stocks": bank,
        "distinct_items_for_successful_parallel_blocks": [
            {"blocks":k,"incoming_quarks":4*k,"incoming_antiquarks":k,
             "charged_receivers":k,"total_stored_charge":k,"work_rungs_gained":5*k,
             "probability_all_succeed_unamplified": float(p**k),
             "probability_all_return_unamplified":float(roundtrip**k)}
            for k in data["quantiles"]]
    }
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="distinct_items_for_successful_parallel_blocks"},indent=2))


if __name__ == "__main__":
    main()
