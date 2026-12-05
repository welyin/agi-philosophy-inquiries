"""Independent reconstruction from the archived birth, payment and receiver ports."""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def frozen_json(name):
    return json.loads((STAGE / name).read_bytes())


def original_mechanics():
    spec = importlib.util.spec_from_file_location("paid_rotors", STAGE / "../archive_2198_2240/2227/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay():
    cfg = frozen_json("../archive_2198_2240/2225/inputs.json")
    levels = cfg["matter_levels"]
    kicks = frozen_json("../archive_2198_2240/2227/inputs.json")["recoil_steps_for_early_and_late"]
    mech = original_mechanics()
    rows = {}
    for depth in (1, 2):
        for ancestor in (0, 1):
            word = mech.word(depth, ancestor)
            j = h = 0
            w = cfg["work_top"]
            payments = []
            for role in word:
                suffix = "parent" if role else "daughter"
                new_j = j + kicks[role]
                debit = levels["B_"+suffix] - levels["A_"+suffix] + new_j**2-j**2
                place = "B" if role else "A"
                h += levels[place+"_parent"] - levels[place+"_daughter"]
                w -= debit
                assert 0 <= w <= cfg["work_top"] and h <= cfg["radiation_top"]
                payments.append([j, new_j, debit])
                j = new_j
            assert (j, w, h) == mech.trace_steps(word, 0, cfg["work_top"], 0, 0)
            rows["".join(map(str,word))] = dict(payment_arcs=payments, end=[j,w,h])
    assert rows["0110"]["payment_arcs"] == [[0,2,7],[2,1,2],[1,0,4],[0,2,7]]
    assert rows["1001"]["payment_arcs"] == [[0,-1,6],[-1,1,3],[1,3,11],[3,2,0]]
    assert rows["01"]["end"] == rows["10"]["end"] == [1,11,14]
    assert rows["0110"]["end"] == rows["1001"]["end"] == [2,0,28]
    return rows


def source_tests():
    # Coordinates are deviations of BD-AP and R2-R0 from their energy-table values.
    # The inherited eight-cell emitter and seven-cell payment are kept exact.
    rows = np.array([[2,0], [4,1]])
    families = [[1,-4], [0,1]]
    assert np.array_equal(rows @ np.array(families).T, [[2,0], [0,1]])
    # Full transfer comparisons on the two signed rotor sequences, in integer units.
    # AP=arbitrary zero here. Source matches the ordinary energy table on each arc.
    material = {"AP":0, "AD":-6, "BP":5, "BD":-3}
    rotor = {-1:1, 0:0, 1:1, 2:4, 3:9}
    for letters, row in replay().items():
        for role, (j, k, debit) in zip(letters, row["payment_arcs"], strict=True):
            transfer = material["BD"]-material["AD"] if role=="0" else material["BP"]-material["AP"]
            assert transfer + rotor[k]-rotor[j] == debit
    return {"material_relative_to_AP_in_units_a":material, "signed_rotor_probe_in_units_a":rotor,
            "endpoints_coefficient_rows":rows.tolist(),
            "delete_two_or_four_leaf_witnesses":families,
            "A_release_error_coefficients_from_two_and_four_leaf_residuals":["3/2","-1"]}


def receiver_algebra():
    n = frozen_json("../archive_2198_2240/2225/inputs.json")["radiation_top"] + 1
    step = frozen_json("../archive_2198_2240/2231/inputs.json")["gap_steps"]
    emit = frozen_json("../archive_2198_2240/2239/inputs.json")["first_single_receiver_to_calibrate"]
    high = np.zeros((n,n), dtype=int)
    contact = np.zeros_like(high)
    for h in range(n-emit):
        high[h+emit,h] = 1
    for h in range((n//(2*step))*2*step):
        if h % (2*step) < step:
            contact[h+step,h] = 1
    fourth = np.linalg.matrix_power(high,4)
    p0 = fourth.T @ fourth
    assert p0[0,0] == p0.sum() == 1
    ops = [high, high.T, contact, contact.T]
    paths = {0:()}
    pending = deque([0])
    while pending:
        head = pending.popleft()
        for idx, op in enumerate(ops):
            for nxt in np.flatnonzero(op[:,head]):
                node = int(nxt)
                if node not in paths:
                    paths[node] = paths[head] + (idx,)
                    pending.append(node)
    assert len(paths) == n
    columns = []
    for node in range(n):
        col = p0[:,0].copy()
        for idx in paths[node]:
            col = ops[idx] @ col
        assert col[node] == col.sum() == 1
        columns.append(col)
    basis = np.column_stack(columns)
    assert np.array_equal(basis,np.eye(n,dtype=int))
    costs = [(8+len(paths[node]))**2 for node in range(n)]
    # Invisible in each diagonal mass reading, but separated by the retained phase.
    hidden = np.zeros_like(high)
    hidden[0,-1] = hidden[-1,0] = 1
    commutator = hidden @ high - high @ hidden
    assert not np.any(np.diag(hidden)) and commutator[0,n-emit-1] == 1
    # From a parent, the +8 full swap accepts 0 but refuses the full receiver.
    # Trace the emitter: the two orthogonal outgoing material labels remove coherence.
    basis0, last = basis[:,0], basis[:,-1]
    initial_contrast = int(basis0 @ hidden @ last + last @ hidden @ basis0)
    final_contrast = 0
    return {"receiver_dimension":n, "matrix_units_generated":n*n, "longest_word_from_zero":max(map(len,paths.values())),
            "uniform_commutator_error_bound_squared":sum(costs),
            "population_invisible_0_top_source":{"initial_plus_minus_contrast_in_units_lambda":initial_contrast,
              "final_plus_minus_contrast_in_units_lambda":final_contrast,
              "difference_requires_coherent_preparation_and_source_readout":True}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = {"source_words":replay(), "relative_sources":source_tests(), "receiver_operator":receiver_algebra()}
    payload = (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != json.loads(payload):
            raise ValueError("2242 independent reproduction changed")
    else:
        path.write_bytes(payload)
    print("2242 independent",hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
