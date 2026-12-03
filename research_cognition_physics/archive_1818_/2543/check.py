"""Same-pulse sector counts and an independent finite-area comparison."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def clean(value):
    return float(f"{value:.12g}")


def counts(lower, upper, forward):
    """Use actual permutations on each conserved-energy block, with one leak address."""
    branches = CONFIG["neutral_control_addresses"]
    lanes = CONFIG["exchange_lanes"]
    block_sizes = (lower, upper, 1)
    label = [block for block, size in enumerate(block_sizes) for _ in range(size)]
    flux = [[0] * 3 for _ in range(3)]
    for neutral in range(branches):
        dest = list(range(len(label)))
        for x in range(lanes):
            y = lower + x
            dest[x], dest[y] = y, x
        if neutral == 0:
            a, b, lost = 0, lower, lower + upper
            new = (b, lost, a) if forward else (lost, a, b)
            dest[a], dest[b], dest[lost] = new
        assert sorted(dest) == list(range(len(dest)))
        for initial, final in enumerate(dest):
            flux[label[initial]][label[final]] += 1
    for i, size in enumerate(block_sizes):
        assert sum(flux[i]) == sum(row[i] for row in flux) == branches * size
    u = Fraction(flux[0][1], lower * branches)
    v = Fraction(flux[1][0], upper * branches)
    leak_a = Fraction(flux[0][2], lower * branches)
    leak_b = Fraction(flux[1][2], upper * branches)
    return flux, (u, v, leak_a, leak_b)


def ratio_bounds(rates, err=0.0):
    u, v, la, lb = map(float, rates)
    return (max(0.0, u-err) / (v+lb+2*err),
            (u+la+2*err) / (v-err))


def normalized_area(energy):
    radius_fraction = 2*energy - energy**2
    return radius_fraction**2


def report():
    dims = CONFIG["shell_dimensions"]
    areas = list(map(normalized_area, CONFIG["wall_energy_fractions"]))
    left_area, right_area = areas[1]-areas[0], areas[2]-areas[1]
    exact, bounded = [], []
    principal = []
    err = CONFIG["conditional_rate_absolute_error"]
    prior = CONFIG["thermal_excitation_probability"]
    for j, clockwise in enumerate(CONFIG["forward_cycles"]):
        counts_table, rates = counts(dims[j], dims[j+1], clockwise)
        u, v, la, lb = rates
        lo, hi = ratio_bounds(rates)
        r = Fraction(dims[j+1], dims[j])
        assert (u/(v+lb) if clockwise else (u+la)/v) == r
        exact.append((lo, hi))
        bounded.append(ratio_bounds(rates, err))
        principal.append({"startup_flux_rows_A_B_L": counts_table,
            "u_v_leakA_leakB": list(map(str, rates)),
            "corrected_dimension_ratio_interval": [clean(lo), clean(hi)],
            "raw_kept_plus_per_lower_start": clean(prior*float(u)),
            "raw_kept_minus_per_upper_start": clean((1-prior)*float(v)),
            "uncorrected_conditional_odds": clean(float(u/v))})
    power = right_area/left_area
    uncertainty = CONFIG["normalized_area_absolute_error"]
    worst_power = (right_area-2*uncertainty)/(left_area+2*uncertainty)
    fit_lower = exact[0][0]**power
    worst_gap = math.log(bounded[0][0])*worst_power-math.log(bounded[1][1])
    assert fit_lower > exact[1][1] and worst_gap > .032
    level = CONFIG["family_failure_probability"]
    sample_size = math.ceil(math.log(16/level)/(2*err**2))
    y = CONFIG["finite_stability_example"]["middle_energy_fraction"]
    h = CONFIG["finite_stability_example"]["wall_energy_step"]
    secant = normalized_area(y+h)-2*normalized_area(y)+normalized_area(y-h)
    second_derivative = 12*(1-y)**2-4
    assert math.isclose(secant,h*h*(second_derivative+2*h*h),abs_tol=4e-15)
    assert secant > 0 > second_derivative
    return {"round":2543,"finite_unitary_edges":principal,
        "three_independent_area_centres":list(map(clean, areas)),
        "spacing_ratio":clean(power),"heldout_minimum_if_area_entropy":clean(fit_lower),
        "heldout_upper_if_contact_stats":clean(exact[1][1]),
        "log_gap_at_nominal":clean(math.log(fit_lower/exact[1][1])),
        "with_calibration_intervals":{"min_area_increment_ratio":clean(worst_power),
            "first_min":clean(bounded[0][0]),"second_max":clean(bounded[1][1]),
            "min_predicted_second":clean(bounded[0][0]**worst_power),
            "positive_log_gap":clean(worst_gap),
            "conditional_starts_per_endpoint_sufficient":sample_size},
        "fixed_wall_example":{"local_second_derivative":clean(second_derivative),
            "same_three_endpoints_second_difference":clean(secant),
            "centre_horizon_radius_fraction":clean(2*y-y*y),
            "finite_crossover_radius_fraction":clean(2/3+h*h/6)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    file = HERE/"results.json"
    data = json.dumps(report(), ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    if parser.parse_args().check:
        if file.read_text(encoding="utf-8") != data:
            raise SystemExit("2543 results differ")
    else:
        file.write_text(data, encoding="utf-8")
    print("2543 main", hashlib.sha256(data.encode()).hexdigest()[:12])
