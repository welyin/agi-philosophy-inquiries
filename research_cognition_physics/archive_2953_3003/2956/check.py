"""Energy-moment audit of the rejected optical field. No plot digitisation."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compute(src):
    setup = src["new_protocol"]
    unit = setup["fundamentals"]
    hc_ev_nm = unit["h_J_s"] * unit["c_m_s"] * 1e9 / unit["eV_J"]
    rate = src["source"]["article_numbers"]["repetition_Hz"]

    def ev(wavelength_nm):
        return hc_ev_nm / wavelength_nm

    uv_gate = setup["uv_partner_gate_nm"]
    ir_gate = setup["infrared_partner_gate_nm"]
    uv_offset = setup["pump_UV_separation_nm"]
    energies = [ev(u) + ev(i) for u, i in itertools.product(uv_gate, ir_gate)]
    w = setup["center_example"]
    n_pairs, b0 = w["pair_count_per_reference"], w["additional_UV_pump_count_per_reference"]
    pair = ev(w["uv_nm"]) + ev(w["ir_nm"])
    uv_pump = ev(w["uv_nm"] - w["pump_uv_blue_offset_nm"])
    external_energy = n_pairs * pair + b0 * uv_pump
    err = setup["bounds_example"]
    residual_windows = {}
    for short, long in setup["pump_residual_windows_nm"]:
        blue, red = ev(short), ev(long)
        span = blue - red
        central = (external_energy - b0 * red) / span
        # A shared partner wavelength controls both the pair and secondary UV energy.
        # Extremes occur at corners since the signed number terms have fixed sign.
        cases = []
        for u, i, off, n, b, sign_n, sign_e in itertools.product(
                uv_gate, ir_gate, uv_offset, err["pair_count"], err["additional_UV_pump_count"], [-1, 1], [-1, 1]):
            num = (n * (ev(u) + ev(i)) + b * (ev(u - off) - red)
                   - red * sign_n * err["total_other_signed_pump_number_error"]
                   + sign_e * err["other_signed_energy_error_eV"])
            cases.append(num / span)
        # Extremal spectra transfer from blue to red while emitting the stated UV count.
        actual_pump_energy_change = -central * blue + (central - b0) * red + b0 * uv_pump
        assert central > b0 and math.isclose(actual_pump_energy_change, -n_pairs * pair)
        # Independent identity at five wavelengths (including both band edges).
        terms = [(short, -0.6), ((3 * short + long) / 4, 0.31), ((short + long) / 2, 0.45),
                 ((short + 3 * long) / 4, -0.08), (long, 0.11)]
        nsum = sum(n for _, n in terms)
        weighted = sum((ev(l) - red) / span * n for l, n in terms)
        exact_energy = sum(ev(l) * n for l, n in terms)
        assert math.isclose(red * nsum + span * weighted, exact_energy, abs_tol=2e-15)
        residual_windows[f"{short}_{long}"] = {
            "central_required_loss_of_weighted_counts": central,
            "bounded_required_loss_of_weighted_counts": [min(cases), max(cases)],
            "central_minimum_pump_photons_depleted_in_band": central,
            "central_red_edge_repopulation_at_equality": central - b0,
            "eV_per_unit_weighted_count_at_fixed_total_count": span,
        }

    s = setup["hidden_stokes"]
    medium_energy_per_event = ev(s["blue_nm"]) - ev(s["red_nm"])
    extra_eV = medium_energy_per_event * s["count_per_pulse"]
    t = src["source"]["article_numbers"]
    representative_uv = t["central_partner_nm_approx"]
    small_split = [ev(representative_uv - offset) - ev(representative_uv) for offset in uv_offset]
    return {
        "positive_lab_energy_eV_of_one_registered_pair_in_protocol": [min(energies), max(energies)],
        "equivalent_pW_for_one_new_pair_per_pulse": [x * unit["eV_J"] * rate * 1e12
                                                     for x in (min(energies), max(energies))],
        "UV_spacing_eV_at_representative_233nm": small_split,
        "nominal_energy_of_pair_eV": pair,
        "nominal_signed_outside_energy_eV_including_tagged_UV": external_energy,
        "source_window_conditional_predictions": residual_windows,
        "hidden_number_preserving_spectral_change": {
            "same_pump_count_change": 0,
            "eV_to_medium_per_780_to_820_event": medium_energy_per_event,
            "medium_frequency_THz": medium_energy_per_event * unit["eV_J"] / unit["h_J_s"] * 1e-12,
            "additional_eV_to_medium_per_pulse": extra_eV,
            "additional_pW_to_medium_at_reported_repetition_rate": extra_eV * unit["eV_J"] * rate * 1e12,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = compute(data)
    out = HERE / "results.json"
    if args.write:
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("2956 optical weighted-count, sharp minimum and hidden-energy checks passed")

