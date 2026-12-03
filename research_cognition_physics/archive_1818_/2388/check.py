"""Two correlated readers, random choice of feedback sign, and delayed feedback."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def binary_entropy(p):
    return -p*math.log(p) - (1-p)*math.log1p(-p)


def enumerate_randomized_feedback(e1, e2, joint, flip, gap):
    # Joint probability of wrong labels at measurement; ordering 00,01,10,11.
    probs = [1-e1-e2+joint, e2-joint, e1-joint, joint]
    assert min(probs) >= -1e-15
    cost1 = cost2 = disagreement = wrong_on_agreement = 0.0
    for (wrong1, wrong2), weight in zip(itertools.product((0,1), repeat=2), probs):
        if wrong1 != wrong2:
            disagreement += weight
        for changes, wt in ((0,1-flip),(1,flip)):
            w = wt*weight
            cost1 += gap*w*(wrong1 ^ changes)
            cost2 += gap*w*(wrong2 ^ changes)
            if wrong1 == wrong2 and (wrong1 ^ changes):
                wrong_on_agreement += w
    return disagreement, cost2-cost1, wrong_on_agreement/(1-disagreement)


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    e1, e2 = [entry[0] for entry in cfg["fig2_reported_error_and_trials"][::2]]
    gap = 2*cfg["EC_micro_eV"]*cfg["gate_offset"]
    rate = cfg["degenerate_transition_rate_per_s"]
    delay = cfg["nominal_feedback_delay_s"]
    retention = math.exp(-2*rate*delay)
    flip = (1-retention)/2
    d_min = abs(e2-e1)
    d_max = min(e1+e2,2-e1-e2)
    advantage = gap*(e2-e1)*retention
    compare = []
    for joint in (0, e1*e2, e1):
        d, residual, consensus_error = enumerate_randomized_feedback(e1,e2,joint,flip,gap)
        assert math.isclose(d, e1+e2-2*joint)
        assert math.isclose(residual, advantage)
        assert math.isclose(joint, (e1+e2-d)/2, abs_tol=1e-15)
        assert math.isclose(consensus_error, flip+retention*joint/(1-d))
        compare.append({"joint_misread":joint,"disagreement":round(d,9),
                        "P_wrong_on_agreement_at_actuation":round(consensus_error,9)})
    wait_factor = math.exp(-2*rate*cfg["proposed_additional_wait_s"])
    kt_mem = 86.17333262145*cfg["design_temperature_memory_K"]
    ref_error = cfg["reference_classification_error_estimate_upper"]
    return {"registered_energy_step_micro_eV":round(gap,8),
            "conditional_future_flip":round(flip,9),
            "prospective_disagreement_range":[round(d_min,6),round(d_max,6)],
            "predicted_gain_per_initial_cycle_micro_eV":round(advantage,9),
            "predicted_gain_per_initial_cycle_J":float(f"{advantage*1.602176634e-25:.9g}"),
            "gain_given_disagreement_micro_eV_range":[round(advantage/d_max,8),round(advantage/d_min,8)],
            "additional_wait_gain_ratio":round(wait_factor,9),
            "with_added_wait_gain_micro_eV":round(advantage*wait_factor,9),
            "max_gain_shift_due_to_bad_common_reference_only_micro_eV":
                 round(2*ref_error*gap*retention,9),
            "three_countermodels_for_joint_error":compare,
            "conditional_erase_entropy_nats_when_two_fair_bits":[round(binary_entropy(d),9) for d in (d_min,d_max)],
            "ideal_reset_work_bound_at_design_T_micro_eV":[round(kt_mem*binary_entropy(d),9) for d in (d_min,d_max)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2) + "\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if path.read_bytes() != payload:
            raise ValueError("2388 result differs")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2388",hashlib.sha256(payload).hexdigest()[:12])
