"""Transfer an inverse-write source certificate to the archived rare tag and signed pointer."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["tag"])
    gate = read(cfg["gate"])
    source = read(cfg["source"])
    t = gate["late_T"]
    strength = math.sqrt(source["source_mean_number_upper"])
    bypass = read(cfg["endpoint"])["times"][str(float(t))]["one_field"]["YY"]
    assert math.isclose(bypass,old["unselected_YY_free"],abs_tol=1e-14)
    ideal_score = -bypass
    rows = {}
    for name, ref in old["models"].items():
        u = math.sqrt(ref["leading_inclusive_tag_probability"])
        k = math.sqrt(source["models"][name]["all_momentum_Ksup2_upper"])
        u_high = u*(1+gate["amplitude_relative_numerical_margin"])
        energy_coefficient = t*k*(1+strength)+u_high
        defect_coefficient = 1+u_high
        def budget(amplitude_error):
            full_error = ref["cubic_amplitude_remainder"]+amplitude_error
            margin = gate["amplitude_relative_numerical_margin"]
            u_low = u*(1-margin)
            interval = [(u_low-full_error)**2, (u*(1+margin)+full_error)**2]
            assert u_low > full_error
            conditional_distance = 2*full_error/(u_low-full_error)
            acceptance = gate["nominal_efficiency"]*(1-gate["tag_relative_efficiency_variation"])*interval[0]
            instrumentation = (2*gate["tag_relative_efficiency_variation"]/(1-gate["tag_relative_efficiency_variation"])
                               +2*gate["false_tag_probability_per_start_upper"]/acceptance
                               +gate["conditional_sign_read_error"])
            signed_lower = (ideal_score-gate["registered_field_score_error"]-2*conditional_distance
                            - instrumentation-gate["statistical_halfwidth"])
            assert gate["independent_starts"]*acceptance >= 2*gate["accepted_samples"]
            return {"tag_interval":interval, "joint_state_distance_given_tag":conditional_distance,
                    "signed_lower_if_bypass_matches":signed_lower}
        null = budget(0)
        for a,b in zip(null["tag_interval"],ref["controlled_tag_probability"]):
            assert math.isclose(a,b,rel_tol=5e-15)
        assert math.isclose(null["signed_lower_if_bypass_matches"],ref["sign_lower_at_registered_exposure"],abs_tol=1e-14)
        binary = budget(defect_coefficient*math.sqrt(cfg["vacuum_defect_only"]))
        mean = budget(energy_coefficient*math.sqrt(cfg["residual_mean_alternative"]))
        assert min(binary["signed_lower_if_bypass_matches"],mean["signed_lower_if_bypass_matches"]) > .00255
        tolerance = cfg["relative_target_amplitude_addition"]*u
        rows[name] = {"nominal":null,"bounded_vacuum_flag":binary,"mean_residual":mean,
                      "maximum_defect_at_target":(tolerance/defect_coefficient)**2,
                      "maximum_mean_at_target":(tolerance/energy_coefficient)**2,
                      "energy_amplitude_coefficient":energy_coefficient}
    confidence = cfg["confidence_failure"]
    efficiency = cfg["monitor_efficiency_lower"]
    def log_trials(defect):
        # Sufficient N >= log(alpha)/(-efficiency*d); quote the power of ten.
        return math.log10(-math.log(confidence)/(efficiency*defect))
    return {"models":rows, "log10_sufficient_starts_zero_clicks_defect":log_trials(cfg["vacuum_defect_only"]),
            "log10_sufficient_starts_stock_limited_mean":
                log_trials(cfg["residual_mean_alternative"]/cfg["monitor_stock_cap"])}


def compare(actual, expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for k,v in actual.items():
            compare(v,expected[k])
    elif isinstance(actual,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            compare(a,b)
    else:
        assert math.isclose(actual,expected,rel_tol=2e-12,abs_tol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    results=calculate()
    if parser.parse_args().check:
        compare(results,read("results.json"))
        print("2903 source certificate, unchanged nominal probability and signed score passed")
    else:
        print(json.dumps(results,indent=2,allow_nan=False))
