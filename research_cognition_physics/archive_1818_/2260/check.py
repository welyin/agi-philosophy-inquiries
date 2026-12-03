"""Same-molecule, two-gate charge readout. Replays published numeric rows offline."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def plain(item):
    if isinstance(item, dict):
        return {k: plain(v) for k, v in item.items()}
    if isinstance(item, (tuple, list, np.ndarray)):
        return [plain(v) for v in item]
    if isinstance(item, (float, np.floating)):
        return round(float(item), 10) + 0.0
    return item


def interval(reading, widths):
    center, error = reading
    return max(0.0, center - widths * error), min(1.0, center + widths * error)


def extrema(mis_minus, mis_plus, read_plus, read_minus, widths):
    """Optimize mean charge on the whole physical simplex, allowing four interval inputs."""
    alo, ahi = interval(mis_minus, widths)
    blo, bhi = interval(mis_plus, widths)
    plo, phi = interval(read_plus, widths)
    mlo, mhi = interval(read_minus, widths)
    # Coordinates are D+, T1, D-. S0 follows by normalization.
    rows = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1], [1, 1, 1],
                     [1, 1, alo], [-1, -1, -ahi], [blo, 1, 1], [-bhi, -1, -1]])
    bounds = np.array([0, 0, 0, 1, phi, -plo, mhi, -mlo])
    vertices = []
    for idx in itertools.combinations(range(len(bounds)), 3):
        face = rows[list(idx)]
        if abs(np.linalg.det(face)) < 1e-11:
            continue
        point = np.linalg.solve(face, bounds[list(idx)])
        if np.all(rows @ point <= bounds + 1e-10):
            vertices.append(point)
    if not vertices:
        return None
    ordered = sorted(vertices, key=lambda x: x[0] - x[2])
    lo, hi = ordered[0], ordered[-1]
    return {"charge_over_e": [lo[0]-lo[2], hi[0]-hi[2]],
            "extreme_populations_Dplus_S_T_Dminus":
                [[p[0], 1-sum(p), p[1], p[2]] for p in (lo, hi)]}


def run(data):
    rows = {}
    for n, count, size, expected in [(3, 244, 37392, {0, 2}), (4, 286, 44530, {1, 3})]:
        source = data["sources"][f"figure_{n}"]
        assert source["size_bytes"] == size and source["data_row_count"] == count
        assert source["column_headers"][8:] == ["Popul_tau_7.0us", "SD_tau_7.0us"]
        subset = source["selected_7us_rows"]
        assert {v[2] for v in subset} == expected
        for line, voltage, panel, fraction, sd in subset:
            assert 1 < line <= count+1 and 0 <= fraction <= 1 and sd > 0
            # Methods' reported discrete '+1' uncertainty is consistent with these 639 intervals.
            assert abs(sd - ((fraction*(1-fraction)/639)**0.5+1/639)) < 1e-12
            rows[n, line] = (voltage, panel, (fraction, sd))

    def pick(fig, line, voltage, index):
        v, code, reading = rows[fig, line]
        assert v == voltage and code == index
        return reading

    a = pick(3, 123, 3.305, 0)
    b = pick(3, 124, -2.745, 2)
    gates = {}
    for label, batch, test in [
            ("Dminus_at_positive_gate_read_as_plus", a, pick(4, 144, 3.305, 1)),
            ("Dplus_at_negative_gate_read_as_minus", b, pick(4, 145, -3.795, 3))]:
        gates[label] = {"trained_on_figure3": batch, "heldout_figure4": test,
                        "observed_minus_predicted": test[0]-batch[0],
                        "sum_of_reported_halfwidths": test[1]+batch[1]}
    controls = [pick(3, 2, -2.745, 0)[0], pick(4, 2, -3.795, 1)[0],
                pick(3, 245, 3.305, 2)[0], pick(4, 287, 3.305, 3)[0]]
    assert min(controls) > .998
    # Actual sweep grid points closest to the read voltages, from two separate read sequences.
    gates_q = {}
    common_response = {}
    for v, lp, lm in [(-2.795, 22, 165), (1.405, 106, 249)]:
        rp, rm = pick(4, lp, v, 1), pick(4, lm, v, 3)
        gates_q[str(v)] = {str(k): extrema(a, b, rp, rm, k) for k in [0, 1, 2]}
        fixed = extrema((a[0], 0), (b[0], 0), rp, rm, 1)
        assert fixed is not None
        common_response[str(v)] = fixed["charge_over_e"]
    assert gates_q["-2.795"]["2"]["charge_over_e"][0] > 0
    assert gates_q["1.405"]["2"]["charge_over_e"][1] < 0

    aa, bb = a[0], b[0]
    kernel = np.array([1-aa, -(1-aa)*(1-bb), -(1-aa*bb), 1-bb])
    instrument = np.array([[1, 1, 1, 1], [1, 0, 1, aa], [bb, 0, 1, 1]])
    assert np.max(abs(instrument @ kernel)) < 1e-12
    samples = [np.ones(4)/4 + sign*data["counterexample_half_step"]*kernel for sign in [-1, 1]]
    assert min(np.concatenate(samples)) > 0
    assert np.allclose(instrument @ samples[0], instrument @ samples[1])

    lines = {}
    for key, table in data["supplementary_table_1_voltages"].items():
        vp_s, vp_t, vt_m, vs_m, _, _ = table["centers"]
        predicted = vt_m + vp_t - vp_s
        lever = table["lever"][0]
        lines[key] = {"positive_neutral_gap_V": vp_t-vp_s, "neutral_negative_gap_V": vs_m-vt_m,
                      "predicted_S_to_Dminus_V": predicted, "published_S_to_Dminus_V": vs_m,
                      "observed_minus_predicted_V": vs_m-predicted,
                      "four_width_sum_V": sum(table["widths"][:4]),
                      "scaled_residual_eV": lever*(vs_m-predicted)}
    example = data["shielded_parallel_calibration_example"]
    low, high = example["gate_voltages_V"]
    midpoint = (low+high)/2
    def stored_difference(bias):
        return 0.5*example["capacitance_F"]*((high-bias)**2-(low-bias)**2)
    assert abs(stored_difference(midpoint)) < 1e-29
    offset = stored_difference(midpoint+example["bias_shift_from_midpoint_V"])
    return plain({"endpoint_transfer": gates, "direct_charge_endpoint_checks": controls,
                  "shielded_capacitor_high_minus_low_eV":
                        [0.0, offset/example["joules_per_eV"]],
                  "bounds_by_sweep_V_and_marginal_width_multiplier": gates_q,
                  "both_settings_using_same_central_a_b_one_observation_width": common_response,
                  "unresolved_direction": {"states": samples, "common_two_readings":
                          (instrument @ samples[0])[1:], "mean_charge_over_e": [p[0]-p[3] for p in samples],
                          "new_probe_triplet_difference": samples[1][2]-samples[0][2]},
                  "spectral_cross_route": lines})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    encoded = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    path = HERE / "results.json"
    if args.check:
        assert path.read_bytes() == encoded
    else:
        path.write_bytes(encoded)
    print("2260", hashlib.sha256(encoded).hexdigest()[:12])
