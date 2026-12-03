"""2306: an electrical field scale, thermal node statements and finite calorimetric tests."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def aperture(x):
    if x == 0:
        return 1.0
    if x == int(x):
        return 0.0
    return abs(math.sin(math.pi*x)/(math.pi*x))


def stencil_values(node, extent):
    step = extent/2
    return [node+j*step for j in (-2,-1,0,1,2)]


def weighted(coefficients, values):
    return math.fsum(c*v for c,v in zip(coefficients, values))


def thermal_response(node, extent, power, coefficients):
    points = stencil_values(node, extent)
    return weighted(coefficients, [aperture(x)**power for x in points])


def paired_sinc_sum(node, offset):
    return 2*node*math.sin(math.pi*offset)/(math.pi*(node*node-offset*offset))


def zero(function, left, right):
    value = function(left)
    assert value*function(right)<0
    for _ in range(60):
        middle = (left+right)/2
        if value*function(middle)>0:
            left = middle
        else:
            right = middle
    return (left+right)/2


def run(inputs):
    a = inputs["A"]
    b = inputs["B_distinct"]
    proposal = inputs["proposal"]
    constants = inputs["constants"]
    flux_quantum = constants["planck_J_s"]/(2*constants["e_C"])
    scale = a["electrical_node_spacing_oe"]
    tesla = constants["oe_to_mu0H_T"]
    length = a["length_um"]*1e-6
    area = flux_quantum/(scale*tesla)
    geom_period = flux_quantum/(length*a["geometric_model_thickness_printed_nm"]*1e-9*tesla)
    first_max = zero(lambda x: math.pi*x*math.cos(math.pi*x)-math.sin(math.pi*x),1.01,1.49)
    level = aperture(1.5)
    same_level = [zero(lambda x: aperture(x)-level,.5,.99),
                  zero(lambda x: aperture(x)-level,1.01,first_max),1.5]
    assert max(abs(aperture(x)-level) for x in same_level)<1e-13
    wide,narrow = proposal["node_windows_in_electrical_periods"]
    coefficients = proposal["stencil_coefficients"]
    rows = {}
    for power in [1,2]:
        reference = thermal_response(1,wide,power,coefficients)
        for n in proposal["electric_nonzero_node_indices"]:
            for extent in [wide,narrow]:
                points = stencil_values(n,extent)
                value = thermal_response(n,extent,power,coefficients)
                if power == 1:
                    analytic = 4*paired_sinc_sum(n,extent/2)-paired_sinc_sum(n,extent)
                    assert math.isclose(value,analytic,rel_tol=2e-13)
                for degree in range(4):
                    assert abs(weighted(coefficients, [(x-n)**degree for x in points])) < 1e-12
                quartic = weighted(coefficients, [(x-n)**4/24 for x in points])
                assert abs(quartic+(extent/2)**4) < 1e-13
                rows[f"power{power}_node{n}_extent{extent}"] = {
                    "actual_field_points_oe": [scale*x for x in points],
                    "power_contrast_in_own_amplitude": value,
                    "ratio_to_own_node1_wide": value/reference,
                    "background_4th_derivative_bound_factor": (extent/2)**4
                }
    ratios = [rows[f"power{m}_node1_extent{narrow}"]["ratio_to_own_node1_wide"]
              for m in (1,2)]
    # Wide read W>0 conditions both hypotheses. Allow absolute error in
    # the wide and held-out narrow contrasts each <= e*W (background included).
    separation = ratios[0]-ratios[1]
    threshold = separation/(2+sum(ratios))
    budget = proposal["example_equal_abs_contrast_error_as_fraction_of_positive_wide_reading"]
    intervals = [[r-(1+r)*budget,r+(1+r)*budget] for r in ratios]
    assert intervals[0][0] > intervals[1][1]
    # Independent dense quadrature checks the rectangular aperture phase formula.
    for x in [.37,1.97,2.43]:
        count = 12000
        quadrature = math.fsum(math.cos(2*math.pi*x*((j+.5)/count-.5))
                               for j in range(count))/count
        assert abs(abs(quadrature)-aperture(x)) < 1e-8
    return {
        "inferred_from_A_electrical_spacing":{
            "area_um2":area*1e12, "thickness_nm_given_length":area/length*1e9,
            "geometric_model_59nm_predicts_oe":geom_period,
            "fractional_field_difference_40_over_geom_minus1":scale/geom_period-1,
            "positive_A_node_locations_oe":[n*scale for n in proposal["electric_nonzero_node_indices"]],
            "positive_B_under_own_period_oe":[n*b["period_oe"] for n in proposal["electric_nonzero_node_indices"]],
            "relative_period_difference_A_over_B_minus1": scale/b["period_oe"]-1,
            "normalized_uniform_first_side_max_position":first_max,
            "A_conditional_first_side_max_field_oe":first_max*scale,
            "A_three_matched_electrical_fields_conditional_oe":[x*scale for x in same_level],
            "A_matched_Ic_nA_conditional":a["critical_current_zero_nA"]*level
        },
        "calibrated_power_proposal":rows,
        "decision_given_positive_wide_readout":{
            "two_models_narrow_wide_ratio":ratios,
            "max_equal_absolute_error_each_contrast_over_observed_wide_strict":threshold,
            "illustrative_error_each_contrast_over_observed_wide":budget,
            "narrow_prediction_over_observed_wide_intervals":intervals,
            "per_field_power_error_to_contrast_multiplier":sum(abs(c) for c in coefficients)
        }
    }


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = clean(run(json.loads((HERE/"inputs.json").read_bytes())))
    payload = (json.dumps(results,indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes()!=payload:
            raise SystemExit("2306 result differs")
    else:
        target.write_bytes(payload)
    print("2306",sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
