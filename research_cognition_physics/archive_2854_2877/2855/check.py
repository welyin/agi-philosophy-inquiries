"""Weak-flavour contrasts scored only with the same preparation's geometry receipt."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(file):
    return json.loads((HERE / file).read_text(encoding="utf-8-sig"))

def calculate():
    cfg = read("inputs.json")
    wall = read(cfg["weak_data"])
    instrument = read(cfg["weak_inputs"])
    geometry = read(cfg["old_geometry"])
    geometry_inputs = read(cfg["old_geometry_inputs"])
    count = cfg["blocks_per_inventory_and_thermal_history"]
    per_block = int(cfg["pions_per_arm_per_block"])
    M = per_block * cfg["min_registered_exposure"]
    clip = cfg["clip"]
    cap = cfg["absolute_raw_mean_cap"]
    false_valid = cfg["wrong_valid_record_probability"]
    norm = instrument["relative_normalization_error"]
    alpha = instrument["one_statistics_failure"]
    old_stat = wall["statistical_halfwidth_per_wall"]
    erasures = geometry["simultaneous_failure_probability"] + cfg["additional_erasure_probability"]
    assert per_block * count == 4 * 10**30
    assert instrument["pion_per_window_per_wall"] == float(per_block * count)
    assert 0 < cap < clip and M >= 999.9999
    # Each score is already divided by its independently registered exposure.
    # This upper bound allows actual exposure a <= a_registered / (1 - norm).
    raw_variance = (1 + instrument["raw_false_trigger_over_null_exposure_upper"]) / ((1 - norm) * M)
    distance = clip - cap
    tail = min(1.0, 2 * math.exp(-distance**2 / (2 * (raw_variance + 2 * distance / (3*M)))))
    truncation_bias = math.sqrt((raw_variance + cap**2) * tail)
    log_two_sided = math.log(2 / alpha)

    def bounds(d):
        bias = truncation_bias + clip*d + 2*clip*false_valid
        variance = raw_variance + cap**2*d + (clip+cap)**2*false_valid
        # A centered returned, clipped block score is bounded by 2*clip.
        linear_term = 2*clip*log_two_sided/(3*count)
        sampling = linear_term + math.sqrt(linear_term**2 + 2*variance*log_two_sided/count)
        rows = {}
        for name,row in wall["signed_thermal_records"].items():
            systematic = row["halfwidth"] - old_stat/(1-norm)
            for probability in [*wall["normal_muon_survival"],wall["flat_interior_at_both"]]:
                assert abs(row["gain"]*probability) + systematic < cap
            new_half = systematic + bias + sampling
            center = row["gain"] * (wall["normal_muon_survival"][1] - wall["normal_muon_survival"][0])
            rows[name] = {"per_arm_halfwidth":new_half, "model_difference_interval":[center-2*new_half,center+2*new_half],
                          "flat_difference_interval":[-2*new_half,2*new_half], "candidate_gap":center-4*new_half}
        return {"erasure_mean_bias_additional":clip*d, "wrong_valid_bias_additional":2*clip*false_valid,
                "block_variance_bound":variance, "aggregate_statistical_halfwidth":sampling, "histories":rows}

    def gap_at(d):
        return min(v["candidate_gap"] for v in bounds(d)["histories"].values())
    lo,hi=0.0,0.01
    assert gap_at(erasures)>0 and gap_at(hi)<0
    for _ in range(55):
        mid=(lo+hi)/2
        if gap_at(mid)>0:
            lo=mid
        else:
            hi=mid
    adversary_open = cfg["min_registered_exposure"] * .25
    assert adversary_open < erasures
    return {"effective_exposure_per_arm_per_block_lower":M, "raw_arm_variance_bound":raw_variance,
            "clipping_probability_upper":tail, "clipping_mean_bias_upper":truncation_bias,
            "total_erasure_budget":erasures, "accepted_erasure_cutoff_for_this_certificate":[lo,hi],
            "registered_case": bounds(erasures), "two_arm_sampling_coverage_lower":1-2*alpha,
            "pions_per_arm_all_blocks":str(per_block*count),
            "geometry_samples_across_all_preparations":str(4*int(geometry_inputs["tries_per_cell"])*count),
            "geometry_and_weak_return_bits_total":count*(cfg["serialized_extra_bits_per_block"]+cfg["old_geometry_and_core_bits"]),
            "additional_beam_preparation_work_per_block_two_arms_upper_GeV":2*per_block*instrument["entire_pion_preparation_energy_wall_GeV_per_pion_upper"],
            "without_within_block_concentration":{"rare_collective_open_probability":adversary_open,
                "raw_normalized_mean":.25,"score_with_geometry_gate":0.0}}

def compare(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(compare(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(compare(i,j) for i,j in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-26)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert compare(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:v["candidate_gap"] for k,v in result["registered_case"]["histories"].items()})
