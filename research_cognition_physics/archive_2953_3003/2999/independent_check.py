"""Nine-setting detector model, fair-sampling certificate and Bell witness."""
import argparse
import itertools
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
SIGNS = (1, -1, 1)  # Bell target in the two different local Schmidt frames.


def bell_prob(x, y, a, b, visibility):
    corr = visibility * SIGNS[x] if x == y else 0
    return (1 + a*b*corr)/4


def detection_model(fidelity):
    visibility = (4*fidelity-1)/3
    thinning = 0.66
    rows = {}
    max_discrepancy = 0
    for x, y in itertools.product(range(3), repeat=2):
        accepted = {(a,b): 0.0 for a,b in itertools.product((-1,1), repeat=2)}
        singles = [0., 0.]
        for target_x, target_y in itertools.product(range(3), repeat=2):
            for (a,b) in accepted:
                weight = bell_prob(target_x, target_y, a, b, visibility)/9
                eff_a = thinning if x == target_x else 0.
                eff_b = thinning if y == target_y else 0.
                singles[0] += weight * eff_a
                singles[1] += weight * eff_b
                accepted[(a,b)] += weight*eff_a*eff_b
        joint = sum(accepted.values())
        normalized = {f"{a},{b}": p/joint for (a,b),p in accepted.items()}
        max_discrepancy = max(max_discrepancy, max(abs(p/joint-bell_prob(x,y,a,b,visibility))
                              for (a,b),p in accepted.items()))
        rows[f"{x},{y}"] = {"single_rates": singles, "coincidence": joint,
                             "conditional_both_signs": normalized}
        assert abs(joint - 0.22**2) < 2e-15 and max(abs(p-.22) for p in singles) < 2e-15
    assert max_discrepancy < 2e-15
    return {"nine_conditional_tables": rows, "visibility": visibility,
            "largest_absolute_difference_from_Bell_plus_white_noise": max_discrepancy,
            "CHSH_max_for_specific_qubit_isotropic_state_nondegenerate_spin_axes": 2*math.sqrt(2)*visibility}


def witness(f):
    # F <= 1/2 + 3 delta/2 for any underlying separable state, with a trace
    # distance delta allowed separately for each of the three Pauli settings.
    delta = (f-.5)*2/3
    max_over_min = ((1+delta)/(1-delta))**2
    # Two orthogonal labels at extremal rate and geometric-mean normalization attain this TV.
    hi_prior = 1/(1+math.sqrt(max_over_min))
    hi_after = hi_prior*max_over_min/(1-hi_prior+hi_prior*max_over_min)
    assert abs((hi_after-hi_prior)-delta) < 1e-12
    return {"fidelity": f, "negativity_lower": f-.5,
            "minimum_weight_unrestricted_part_in_mix_with_separable": 2*f-1,
            "minimum_maximum_setting_trace_distance_from_common_separable": delta,
            "minimum_ratio_of_extreme_relative_acceptances_in_one_setting": max_over_min}


def calculate():
    f, err = .729, .028
    q = 0.404*0.67*0.81
    return {"source": {"doi": "10.1038/nature18592", "coincidences_dd": 1378, "dd_fidelity": f,
                       "reported_width": err, "photon_mean": .17, "one_photon_transmission_from_optics": q,
                       "pair_transmission_from_optics": q*q, "rounded_pair_transmission": .048},
            "witness": {str(k): witness(f-k*err) for k in [0, 1, 2]},
            "detector_countermodel": detection_model(f),
            "example_all_attempt_negativity_lower_if_independently_flagged_and_qubits": .048*(f-.5)}


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a, str):
        return a == b
    return math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-15)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=calculate()
    if args.write:
        OUT.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n", encoding="utf8")
    elif not matches(data, json.loads(OUT.read_text(encoding="utf8"))):
        raise SystemExit("Independent witness mismatch")
    else:
        print("2999 independent: 9 settings and conditional entanglement certificates passed")
