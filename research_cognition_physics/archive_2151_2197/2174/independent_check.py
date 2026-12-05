"""Actual 2173 pulse record, finite classical message, and optimal partner recovery."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2173"
IDS = np.arange(7)
BANK = np.array([2-int(i).bit_count() for i in IDS])
DARK = np.zeros((7,2))
DARK[[4,2],0] = [1/math.sqrt(2), -1/math.sqrt(2)]
DARK[[4,2,1],1] = np.array([1,1,-2])/math.sqrt(6)


def pulse_train(angles, sites, matrices):
    for j, angle in enumerate(angles):
        bit = sites[j % len(sites)]
        rot = np.eye(7)
        for k in range(7):
            if k & bit or BANK[k] == 0:
                continue
            a = angle * math.sqrt(BANK[k])
            c, s = math.cos(a), math.sin(a)
            l = k | bit
            rot[k,k], rot[k,l], rot[l,k], rot[l,l] = c, -s, s, c
        matrices = rot @ matrices
    return matrices


def overlap(cols, reader):
    return sum(float(np.trace(reader.T @ x))**2/4 for x in cols)


def trace_root_score(x):
    # For a two-dimensional positive definite matrix.
    return float((np.trace(x) + 2*math.sqrt(max(0, np.linalg.det(x))))/4)


def tangent(x):
    return (np.eye(2)+math.sqrt(np.linalg.det(x))*np.linalg.inv(x))/4


def optimize_group(group, branches, gram):
    """Sharp one real shell unitary for this coarse classical message."""
    idx = list(group)
    weight = np.zeros(3)
    if len(idx) == 1:
        weight[idx[0]] = 1
    elif 0 in idx and 1 in idx:
        lo, hi = 0., 1.
        for _ in range(60):
            x = (lo+hi)/2
            base = x*gram[0]+(1-x)*gram[1]
            if np.trace(tangent(base) @ (gram[0]-gram[1])) > 0:
                lo = x
            else:
                hi = x
        weight[0] = (lo+hi)/2
        weight[1] = 1-weight[0]
    else:
        weight[next(i for i in idx if i != 2)] = 1
    base = sum(weight[i]*gram[i] for i in idx)
    summed = sum(math.sqrt(weight[i])*branches[i] for i in idx)
    l, sv, rt = np.linalg.svd(summed, full_matrices=False)
    reader = l @ rt
    actual = overlap([branches[i] for i in idx], reader)
    assert np.linalg.norm(reader.T @ reader - np.eye(2)) < 1e-12
    lower = float(sum(sv)**2/4)
    upper = lower if len(idx) == 1 else max(
        float(np.trace(tangent(base) @ gram[i])) for i in idx)
    assert abs(upper-lower) < 3e-13 and abs(actual-lower) < 3e-13
    return actual, weight


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, (np.ndarray, list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (float,np.floating)):
        return round(float(x),10) if abs(x)>5e-11 else 0.0
    return x


def calculate():
    raw = (OLD/"inputs.json").read_bytes()
    cfg = json.loads(raw)
    assert cfg["shell_basis"] == [format(i, "03b") for i in range(7)]
    assert cfg["heat_excited_probability"] == "1/4"
    middle = cfg["late_page_after_encoder_pulse"]
    assert middle == 15
    sites = [4,2,1]
    birth = pulse_train(list(map(float,cfg["birth_angles"])), sites[:2], np.eye(7)[:,[0,2]])
    angles = list(map(float,cfg["encoder_angles"]))
    early = pulse_train(angles[:middle], sites, birth)
    branches = [np.where((BANK==b)[:,None], early, 0.) for b in range(3)]
    gram = [x.T @ x for x in branches]
    assert np.allclose(sum(gram),np.eye(2))
    assert all(np.linalg.norm(branches[i].T @ branches[j])<1e-15
               for i in range(3) for j in range(i))
    later = pulse_train(angles[middle:], sites, np.eye(7))
    fixed = overlap(branches, later.T @ DARK)
    old = json.loads((OLD/"results.json").read_bytes())
    assert abs(fixed - old["midpoint_bank_page_sealed"]["lower_code_and_Bell"]) < 6e-11
    cases = {
        "none":[(0,1,2)], "is_0":[(0,),(1,2)], "is_1":[(1,),(0,2)],
        "is_2":[(2,),(0,1)], "full_level":[(0,),(1,),(2,)],
    }
    scores = {key:sum(optimize_group(g,branches,gram)[0] for g in groups)
              for key, groups in cases.items()}
    no_weights = optimize_group(cases["none"][0], branches,gram)[1]
    minima = []
    probs = []
    conclusive_actual = 0.
    det_actual = 0.
    dims = np.eye(7)
    for b, x in enumerate(branches):
        l, sv, rt = np.linalg.svd(x, full_matrices=False)
        if b==2:
            assert len(IDS[BANK==b]) == 1 and sv[1] < 1e-13
            sv[1] = 0.
        low = sv[1]**2
        det_actual += (sum(sv)**2)/4
        minima.append(low)
        probs.append(np.trace(gram[b])/2)
        # A two-frame in the seven-dimensional shell, pulled back by a fixed rotation.
        if low > 0:
            spare = dims[:,BANK!=b][:,:2]
            ratio = sv[1]/sv
            frame = (l*ratio + spare*np.sqrt(np.maximum(0.,1-ratio**2))) @ rt
        else:
            frame = dims[:,BANK!=b][:,:2]
        assert np.linalg.norm(frame.T @ frame-np.eye(2)) < 1e-12
        success_map = frame.T @ x
        assert np.linalg.norm(success_map-np.sqrt(low)*np.eye(2))<2e-13
        conclusive_actual += np.trace(success_map.T @ success_map)/2
    assert abs(sum(minima)-conclusive_actual)<1e-12
    assert abs(det_actual-scores["full_level"])<1e-12
    assert 0.42<scores["none"]<0.43 and scores["full_level"]>0.85
    assert abs(scores["is_0"]-scores["is_1"])<1e-12
    assert abs(sum(probs)-1)<1e-12
    return rounded({
        "2173_inputs_raw_sha256": hashlib.sha256(raw).hexdigest(),
        "pulse_numbers_birth_and_early_encoder": [len(cfg["birth_angles"]),middle],
        "compressed_record_effects_b0_b1_b2": gram,
        "record_probabilities_Bell_trial": probs,
        "registered_uncorrected_F": fixed,
        "deterministic_F_optimal_by_relay_message": scores,
        "joint_positive_heat_and_encoded_Bell_by_message": {k:v/4 for k,v in scores.items()},
        "no_message_dual_weight_b0_b1_b2": no_weights,
        "probabilities_exact_heralded_return_per_input_b0_b1_b2": minima,
        "total_exact_heralded_return": conclusive_actual,
        "joint_exact_flag_and_positive_heat": conclusive_actual/4,
        "positive_heat_after_full_deterministic_feedback": 0.25,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = json.dumps(calculate(), ensure_ascii=False, indent=2)
    path = HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(out)
    else:
        path.write_text(out+"\n",encoding="utf-8")
    print("2174 independent PASS", hashlib.sha256(out.encode()).hexdigest()[:12])
