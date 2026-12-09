"""Analyze coincidence normalization and finite detector acceptance of the two MZIs."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def interferometer(n, delay, ratio, phase, sign=1):
    matrix = np.zeros((n+delay,n),complex)
    k = np.arange(n)
    matrix[k,k] = sign
    matrix[k+delay,k] = math.sqrt(ratio)*np.exp(1j*phase)
    return matrix/math.sqrt(2*(1+ratio))


def relative_eigenvalue(a, b):
    val, vec = np.linalg.eigh(a)
    root_inv = (vec/np.sqrt(val))@vec.conj().T
    return float(np.linalg.eigvalsh(root_inv@b@root_inv)[-1])


def acceptance(params):
    e1, e2, e3, ratio = params
    mats = []
    for theta2,theta1 in itertools.product([0,math.pi/2], repeat=2):
        port1 = interferometer(6,1,e3,theta1)@interferometer(4,2,e1,theta2)
        port2 = interferometer(4,2,e2,theta2,sign=-1)
        s = ratio*port1.conj().T@port1 + port2.conj().T@port2
        assert s.shape == (4,4) and np.linalg.eigvalsh(s)[0]>0
        mats.append(s)
    eig = [np.linalg.eigvalsh(s) for s in mats]
    return {
        "spectral_range_by_setting_relative_units":[[v[0],v[-1]] for v in eig],
        "largest_basis_change_for_same_state":max(relative_eigenvalue(a,b) for a,b in itertools.product(mats,repeat=2)),
        "largest_within_setting_max_over_min":max(v[-1]/v[0] for v in eig),
        "trace_over_four":float(mats[0].trace().real)/4,
    }


def rates(data):
    w = data["count_workbook"]
    rate, sec = data["qudit_trains_per_s"],data["seconds_per_phase_pair"]
    settings = data["local_phase_settings_per_side"]
    shots = rate*sec
    t_a,t_b = [10**(-v/10) for v in data["fiber_dB_signal_idler"]]
    mu = data["average_generated_pairs_per_qudit_train"]
    singles = np.array(data["reported_average_singles_per_s_A1_A2_B1_B2"])/rate
    rows = []
    for total, ports in zip(w["totals_per_trial"], w["coincidences_by_detector_A1_A2_B1_B2_per_trial"]):
        assert sum(ports[:2]) == total == sum(ports[2:])
        detected = total/(shots*settings**2)
        tagged = total/(shots*t_a*t_b)
        tagged_detected_singles = np.array(ports)/(shots*settings*np.array([t_b,t_b,t_a,t_a]))
        topup = singles-tagged_detected_singles
        assert all(topup>0)
        one_side_emission = sum(topup[:2])/t_a+sum(topup[2:])/t_b
        assert tagged+one_side_emission<mu
        rows.append({
            "coincidences_per_s":detected*rate, "coincidences_per_qudit_train":detected,
            "coincidences_per_expected_generated_pair":detected/mu,
            "coincidences_per_expected_pair_surviving_both_fibers":detected/(mu*t_a*t_b),
            "B_coincidences_per_A_single":detected/sum(singles[:2]),
            "A_coincidences_per_B_single":detected/sum(singles[2:]),
            "classical_pre_fiber_tagged_pair_prob":tagged,
            "classical_marginal_fill_one_side_prob":one_side_emission,
            "total_active_pre_fiber_emission_prob":tagged+one_side_emission,
            "extra_never_detected_pairs_to_match_mu":mu-tagged-one_side_emission,
            "min_nonnegative_single_fill_per_s":float(min(topup))*rate,
        })
    return rows


def calculate(data):
    av = {k:acceptance(v) for k,v in data["MZI_ratios_2bit1_2bit2_1bit1_detector1relative"].items()}
    f, err = data["target_fidelity_and_four_run_sd"]
    return {
        "receiver_acceptance":av,
        "joint_largest_basis_change_for_same_input_state":
            av["Alice"]["largest_basis_change_for_same_state"]*av["Bob"]["largest_basis_change_for_same_state"],
        "two_fiber_survival":10**(-sum(data["fiber_dB_signal_idler"])/10),
        "resource_by_trial":rates(data),
        "trusted_fidelity_high_Schmidt_number_weight_lower":{
            f"at_most_{r}_remainder":[max(0,(f-i*err-r/4)/(1-r/4)) for i in (0,1,2)]
            for r in [2,3]},
    }


def source_check(path, data):
    import xlrd
    ref = data["count_workbook"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ref["sha256"]
    sheet = xlrd.open_workbook(str(path)).sheet_by_name(ref["worksheet"])
    assert sheet.nrows == ref["data_rows"]+2
    ports = [[0]*4 for _ in range(4)]
    for i in range(2,sheet.nrows):
        row = sheet.row_values(i)
        for trial in range(4):
            count = int(row[8+trial])
            ports[trial][int(row[6])-1] += count
            ports[trial][int(row[2])+1] += count
    assert ports==ref["coincidences_by_detector_A1_A2_B1_B2_per_trial"]


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(format(v,".10g")) if isinstance(v,(float,np.floating)) else v


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-xls",type=Path)
    args=parser.parse_args()
    data=json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))
    if args.source_xls:
        source_check(args.source_xls,data)
    output=rounded(calculate(data))
    target=BASE/"independent_results.json"
    if args.check:
        if output!=json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3828 independent results differ")
        print("3828 independent check passed")
    else:
        target.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
