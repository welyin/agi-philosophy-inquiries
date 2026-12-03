"""Reproduce the printed rate calibration and finite-band cascade tests."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def conditional_interval(x, y, loss1, loss2, band):
    low = max(band[0], x[0] - loss1[1], y[0] + loss2[0])
    high = min(band[1], x[1] - loss1[0], y[1] + loss2[1])
    return None if low > high else [low, high]


def infer_rate(h):
    r, dr = h["trigger_Hz"]
    c, dc = h["collection_given_trigger"]
    p, dp = h["cw_detected_coincidence_per_input"]
    l, dl = h["longpass_transmission"]
    rate, spread = h["published_net_counts_per_hour"]
    hours = h["detection_hours"]
    coefficient = 3600 * h["acquisition_fraction"] / h["cw_detector_duty"]

    def scale(trigger, collection, coincidence, transmission):
        return coefficient * trigger * collection * coincidence / transmission**2

    baseline = scale(r, c, p, l)
    predicted = baseline * h["assumed_spectral_factor"][0]
    background_removed = (h["observed_three_bins"][0] - 3*h["background_per_bin"][0]) / hours
    assert round(background_removed, 1) == rate
    assert round(predicted, 1) == h["published_prediction_per_hour"][0]
    return {
        "detected_per_hour_at_unit_spectral_factor": baseline,
        "rounded_table_prediction_per_hour": predicted,
        "three_bins_background_removed_per_hour": background_removed,
        "effective_spectral_factor_using_published_rate": rate / baseline,
        "effective_factor_if_all_printed_marginal_intervals_hold": [
            (rate-spread) / scale(r+dr, c+dc, p+dp, l-dl),
            (rate+spread) / scale(r-dr, c-dc, p-dp, l+dl),
        ],
    }


def audit_converters():
    # A finite discrete optical window, vacuum plus four slots and both polarizations.
    # Optical energy 0 denotes vacuum; the other three fields are first bank,
    # second bank and a bypass occupation, each with unit gap.
    def energy(state):
        frequency, pol, first, second, bypass = state
        return frequency + first + second + bypass

    support = [(0, "-")] + [(f, p) for f in range(100, 104) for p in "HV"]
    entering, middle, outgoing = [], [], []
    for frequency, pol in support:
        initial = (frequency, pol, 1, 0, 0)
        shifted = (frequency + int(frequency != 0), pol, 0, 0, int(frequency == 0))
        final = (frequency, pol, 0, 1, 0)
        assert energy(initial) == energy(shifted) == energy(final)
        entering.append(initial)
        middle.append(shifted)
        outgoing.append(final)
    # Disjoint domain/range at each local exchange. Outside these pairs use I.
    for before, after in [(entering, middle), (middle, outgoing)]:
        assert set(before).isdisjoint(after)
        assert len(set(before)) == len(set(after)) == len(support)
    assert [x[:2] for x in outgoing] == support
    assert len({x[2:] for x in outgoing}) == 1
    return {"verified_vacuum_plus_one_photon_basis_columns": len(support),
            "coherences_including_diagonal_preserved": len(support)**2,
            "first_bank_change_in_spacing_units": -1, "second_bank_change_in_spacing_units": 1}


def calculate(data):
    units = data["SI_exact"]
    c, h_ev = units["c_m_s"], units["h_J_s"]/units["e_J_per_eV"]
    old = data["hubel"]
    n1, n2 = old["printed_wavelength_sweep_nm"]
    bandwidth = old["primary_photon_bandwidth_nm"]
    span = c*1e9 * bandwidth / (n1*n1 - (bandwidth/2)**2)
    shift = c*1e9 * (n1-n2)/(n1*n2)
    q = data["proposed_two_bin_readout"]
    spacing = q["bin_separation_Hz"]
    delay = 1/(2*spacing)
    phase = 2*math.pi*delay*q["certified_halfwidth_Hz"]
    error = (1-q["visibility_min"]*math.cos(phase+q["phase_error_bound_rad"]))/2
    mean = q["mean_spectral_acceptance_demo"]
    bin_range = [max(0, 1-1/(2*mean)), min(1, 1/(2*mean))]
    cases = []
    for ph in bin_range:
        response = [2*mean*(1-ph), 2*mean*ph]
        assert all(-1e-12 <= v <= 1+1e-12 for v in response)
        cases.append({"accepted_high": ph, "per_bin_acceptance": response,
                      "ideal_delay_contrast_low_minus_high": 1-2*ph})
    # Local Gibbs cells swap through the occupied spectral rail (vacuum has a bypass).
    heat_prob = {j: 0.0 for j in (-1, 0, 1)}
    for left, p_left in [(0, 2/3), (1, 1/3)]:
        for right, p_right in [(0, 4/5), (1, 1/5)]:
            # Registers (left, forward, right, return) in energy-gap units.
            cells = [left, 0, right, 0]
            for a, b in [(0, 1), (1, 2), (1, 3), (3, 0)]:
                cells[a], cells[b] = cells[b], cells[a]
                assert sum(cells) == left + right
            assert cells == [right, 0, left, 0]
            heat_prob[left-right] += p_left*p_right
    mean_heat_units = heat_prob[1]-heat_prob[-1]
    assert math.isclose(mean_heat_units, 2/15)
    # Independently enumerate exact integer energies using half-open Python ranges.
    x, y, l1, l2, band = [19,21], [14,16], [0,4], [-1,2], [14,22]
    allowed = sorted({e for a in range(x[0],x[1]+1) for b in range(y[0],y[1]+1)
                      for e in range(band[0],band[1]+1)
                      if l1[0] <= a-e <= l1[1] and l2[0] <= e-b <= l2[1]})
    bounds = conditional_interval(x,y,l1,l2,band)
    assert allowed == list(range(bounds[0],bounds[1]+1))
    assert conditional_interval([16,16],[16,16],[0,3],[0,3],[5,25]) == [16,16]
    return {
        "hubel_rate": infer_rate(old),
        "published_width_and_scan_scales": {
            "0p4_nm_width_at_776_nm_GHz": span/1e9,
            "0p6_nm_scan_GHz": shift/1e9, "0p6_nm_scan_meV": h_ev*shift*1e3,
            "shalm_separate_pump_width_neV": h_ev*data["shalm"]["pump_bandwidth_MHz_mean_standard_deviation"][0]*1e15
        },
        "complete_optical_identity": audit_converters(),
        "finite_thermal_cells_example": {
            "initial_excitation_prob_left_right": [1/3, 1/5],
            "right_heat_probability_minus_zero_plus": [heat_prob[j] for j in (-1,0,1)],
            "right_mean_heat_meV": h_ev*spacing*1e3*mean_heat_units
        },
        "interval_example_arbitrary_energy_unit": bounds,
        "new_two_bin_experiment": {
            "photon_energy_shift_meV": spacing*h_ev*1e3, "delay_ps": delay*1e12,
            "vacuum_path_imbalance_mm": c*delay*1e3, "finite_bin_error_ideal": (1-math.cos(phase))/2,
            "worst_sort_error_with_calibration": error, "worst_contrast_error": 2*error,
            "extremal_responses_at_same_rate": cases,
            "allowed_centroid_span_meV": (bin_range[1]-bin_range[0])*h_ev*spacing*1e3
        }
    }


def rounded(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    payload = json.dumps(rounded(calculate(inputs)), indent=2, ensure_ascii=False) + "\n"
    target = ROOT/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != payload:
            raise SystemExit("Stored results differ")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as out:
            out.write(payload)
    print("2162 main PASS", hashlib.sha256(payload.encode()).hexdigest()[:12])
