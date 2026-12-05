"""Cross the remote birth page with a paid, time-resolved response calibration."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def api(path):
    return runpy.run_path(str(HERE / path))


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0)


def heat_tables(contract, contract_dir=HERE):
    gate = api(contract_dir / contract["heat_gate"])["compose"](read(contract_dir / contract["heat_setup"]))
    source = read(contract_dir / contract["source"])
    pa = source["probability_excited_A"]
    pb = source["probability_excited_B"]
    tables = np.zeros((2, 4))
    for pulse, relation in enumerate(([0, 1], [-0.5j, math.sqrt(0.75)])):
        for a, initial in np.ndindex(2, 2):
            weight = (pa if a else 1 - pa) * (pb if initial else 1 - pb)
            state = gate @ np.kron(relation, np.eye(4)[:, 2*a + initial])
            final = (np.abs(state.reshape(2, 2, 2))**2).sum(axis=(0, 1))
            tables[pulse, 2*initial:2*initial+2] += weight * final
    same(112*tables, [[60, 24, 0, 28], [66, 18, 5, 23]])
    return tables


def four_screens(crossings, controls, screens, coupling):
    h = screens[1] - screens[0]
    same(np.diff(screens), [h, h, h])
    signed = [(loc, q) for _, loc, q in crossings]
    signed.extend((loc, -q) for _, loc, q in controls)
    def tent(loc, center):
        return max(0, h - abs(center - loc))
    signal = -coupling*sum(q*(tent(loc, screens[1]) - tent(loc, screens[2])) for loc, q in signed)
    # Four area samples from the retarded linear response with arbitrary quadratic blank.
    areas = [3 - s + 0.4*s*s - coupling*sum(q*max(0, s-loc) for loc, q in signed)
             for s in screens]
    same(signal, np.dot([1, -3, 3, -1], areas))
    return signal


def calculate(spec):
    contract_path = HERE / spec["heat_and_worldline_contract"]
    contract = read(contract_path)
    page = read(spec["archive_page"])
    tables = heat_tables(contract, contract_path.parent)
    weights = tables[1] - tables[0]
    flux_factor = float(weights @ [0, 1, -1, 0])
    same(flux_factor, -11/112)
    for setting, fractions in (("C", tables), ("Q", np.tile(tables.mean(axis=0), (2, 1)))):
        same(fractions @ [0, 1, 0, 1], page["states"][setting]["thermal_B_final_high_given_B2_0_1"])
    geo = api(spec["physical_worldlines"])
    cfg = read(contract_path.parent / contract["clock_and_aperture"])
    m = read(contract_path.parent / contract["mass_receiver"])["receiver_rest_mass"]
    gap = read(contract_path.parent / contract["KG"])["retuned"]["proper_gaps_a_b_KG"][1]
    gamma = 8*math.pi*read(contract_path.parent / contract["linear_optics"])["new_static_fixture"]["geometry_length_per_KG_energy"]
    times = spec["emission_times"]
    fixed = np.array(spec["fixed_middle_preparation"])
    mixture = np.array(spec["fair_endpoint_preparation"])
    same([fixed.sum(), mixture.sum(), fixed@times], [1, 1, mixture@times])
    old_screens = read(spec["old_four_screen_result"])["screens"]
    center = cfg["emitter_position"] + cfg["receiver_separation_from_emitter"]
    center += gap/2 * (cfg["emitter_position"]-times[1])/m
    h = spec["new_screen_spacing"]
    screens = center + h*np.array([-1, 0, 1, 2])
    moments = []
    old, new, conditioned = [], [], []
    arrivals = []
    for time in times:
        payment_rows = []
        for initial, final in np.ndindex(2, 2):
            args = (cfg, m, contract["central_mass_at_both_low"], gap, initial, final)
            paid = geo["one_history"](*args, final, time)
            before = geo["one_history"](*args, initial, time)
            payment_rows.append(four_screens(paid, before, screens, gamma))
            if (initial, final) != (0, 1):
                continue
            arrivals.append(paid[1][1])
            assert paid[1][0] == "right" and paid[1][2] == before[1][2] == m
            window_pairs = []
            for bounds in cfg["windows"].values():
                def moment(history, order):
                    return sum(q*loc**order for _, loc, q in history if bounds[0] < loc < bounds[1])
                window_pairs.append([moment(paid, n)-moment(before, n) for n in (0, 1)])
            moments.append(window_pairs)
            old.append(four_screens(paid, before, old_screens, gamma))
            new.append(four_screens(paid, before, screens, gamma))
        same(payment_rows, [0, new[-1], -new[-1], 0])
        conditioned.append(float(weights @ payment_rows))
    same(np.tensordot(fixed-mixture, moments, axes=1), np.zeros((4, 2)))
    same(np.array(moments)[:, -1, :], np.zeros((3, 2)))
    same(fixed@old, mixture@old)
    same(conditioned, np.array(new)*flux_factor)
    # Moment-only identifiability: the kernel (1,-2,1) changes the held-out screen.
    moment_matrix = np.array([[1, 1, 1], times])
    assert np.linalg.matrix_rank(moment_matrix) == 2
    same(moment_matrix @ [1, -2, 1], [0, 0])
    assert np.linalg.matrix_rank(np.vstack((moment_matrix, new))) == 3
    contrast = float((fixed-mixture) @ conditioned)
    old_to_new = contrast / old[0]
    same(old_to_new, 99/8960)
    fraction = spec["blind_middle_fraction"]
    blinded = np.array([0.5*(1-fraction), fraction, 0.5*(1-fraction)])
    same(blinded @ times, times[1])
    spacing = abs(arrivals[0]-center)
    assert 0 < spacing < h and screens[0] > cfg["emitter_position"]+cfg["receiver_separation_from_emitter"]
    same(new[1]-(new[0]+new[2])/2, -gamma*m*1.5*spacing)
    limits = spec["new_design_bounds"]
    clock_error = 4*gamma*m*abs(flux_factor)*limits["arrival_mean_absolute_deviation_including_clock"]
    # Bounds below apply to the already reported full page-and-timing contrast.
    screens_error = 64*limits["per_raw_conditional_mean_screen_area"]
    total_error = clock_error + screens_error + limits["remaining_contrast_error_after_independent_control"]
    assert abs(contrast) > total_error
    return {
        "qualified_supply_per_source_block": page["per_source_block_before_page_readout"],
        "joint_i_f_probabilities_times_112_off_on": np.rint(112*tables).astype(int).tolist(),
        "page_contrast_weights_times_112": np.rint(112*weights).astype(int).tolist(),
        "conditional_net_heat_page_difference_C_Q_in_gap_units": [flux_factor, 0],
        "one_paid_gap": gap, "one_pulse_energy": gap/2, "emission_times": times,
        "window_order": list(cfg["windows"]), "full_null_flux_difference_I0_I1_per_time": moments,
        "right_mass_crossing_lambda": arrivals, "old_screens": old_screens, "new_screens": screens.tolist(),
        "conditional_gravity_example": {
            "old_four_areas_by_time": old, "old_fixed_and_mixed": [float(fixed@old), float(mixture@old)],
            "new_four_areas_by_time": new, "new_net_page_C_by_time": conditioned,
            "sharp_new_single_payment_range_fixed_mean_time": sorted([float(fixed@new), float(mixture@new)]),
            "new_page_C_fixed_mixed_blind": [float(p@conditioned) for p in (fixed, mixture, blinded)],
            "new_page_Q_all_three": [0, 0, 0], "new_page_C_fixed_minus_mixed": contrast,
            "new_page_timing_contrast_over_old_t0_full_payment": old_to_new,
            "new_page_C_blind_minus_mixed_over_fixed_minus_mixed": fraction,
            "timing_error_budget": clock_error, "readout_error_budget": screens_error,
            "total_target_absolute_error": total_error, "signal_minus_target_error": abs(contrast)-total_error}}


def tidy(value):
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tidy(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 12) or 0.0
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tidy(calculate(read("inputs.json")))
    data = (json.dumps(result, indent=2, ensure_ascii=False)+"\n").encode()
    if args.check:
        assert result == read("results.json"), "Stored results differ"
    else:
        (HERE / "results.json").write_bytes(data)
    print("1994", hashlib.sha256(data).hexdigest()[:12],
          "C fixed minus lottery", result["conditional_gravity_example"]["new_page_C_fixed_minus_mixed"])
