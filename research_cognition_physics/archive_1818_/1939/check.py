"""Compare neutral mass differences, photon energies and complete transitions."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def interval(function, inputs, widths):
    choices = [(x - widths * e, x + widths * e) for x, e in inputs]
    values = [function(*point) for point in itertools.product(*choices)]
    return [min(values), max(values)]


def relative_shape(si_mass, s_mass, d_mass, si_energy, s_energy, d_energy):
    mass_ratio = (s_mass + d_mass) / (si_mass + d_mass)
    energy_ratio = (s_energy - d_energy) / (si_energy - d_energy)
    return mass_ratio / energy_ratio - 1


def numbers():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    species = ("Si", "S", "D")
    masses = [cfg["mass_endpoints_u"][key] for key in ("Si", "S", "D_offset")]
    wavelengths = [cfg["binding_wavelength_pm"][key] for key in species]
    ms, mt, d = (x[0] for x in masses)
    ls, lt, ld = (x[0] for x in wavelengths)
    molar = cfg["molar_Planck_J_s_per_mol_2005"]
    c = cfg["speed_of_light_m_per_s"]
    k = 1e3 * molar[0] / c
    ev_per_u = cfg["hc_eV_m_display_2005"] / k
    recoil_table = cfg["table_VII_photon_eV_error_transition_eV"]
    raw = []
    recoil = {}
    for tag in species:
        lines = recoil_table[tag]
        # Summing marginal widths gives the exact extrema in the raw line box.
        energy = sum(line[0] for line in lines)
        raw.append([energy, sum(line[1] for line in lines)])
        recoil[tag] = sum(line[2] - line[0] for line in lines)
    binding = [cfg["table_VIII_binding_eV"][tag] for tag in species]

    def absolute_diff(si, sulfur, l_si, l_s, molar_h):
        gamma = (1 / l_s - 1 / l_si) * 1e15 * molar_h / c
        return 1 - (sulfur - si) / gamma

    def wave_shape(si, sulfur, offset, l_si, l_s, l_d):
        return relative_shape(si, sulfur, offset, 1 / l_si, 1 / l_s, 1 / l_d)

    branch = {tag: 1 - (mass + d) / (k * 1e12 * (1 / wave - 1 / ld))
              for tag, mass, wave in (("Si", ms, ls), ("S", mt, lt))}
    published = cfg["nature_authors_published_residuals_1e_minus7"]
    assert all(abs(branch[tag] * 1e7 - published[tag][0]) <
               0.03 * published[tag][1] for tag in ("Si", "S"))
    m_gap = (mt - ms) * ev_per_u
    gamma_gap = k * 1e12 * (1 / lt - 1 / ls) * ev_per_u
    windows = {}
    for count in (1, 5):
        windows[str(count)] = {
            "no_D_relative": interval(absolute_diff, masses[:2] + wavelengths[:2] + [molar], count),
            "common_scale_free_wavelength": interval(wave_shape, masses + wavelengths, count),
            "common_scale_free_photon_only": interval(relative_shape, masses + raw, count),
            "common_scale_free_full_transition_table_VIII": interval(relative_shape, masses + binding, count)
        }
    assert windows["1"]["no_D_relative"][0] < 0 < windows["1"]["no_D_relative"][1]
    assert windows["1"]["common_scale_free_wavelength"][0] < 0 < windows["1"]["common_scale_free_wavelength"][1]
    assert windows["5"]["common_scale_free_photon_only"][1] < 0
    si_slope = (ms + d) / (1 / ls - 1 / ld)
    si_pred_s = si_slope * (1 / lt - 1 / ld) - d
    # Two distinct endpoints always fit a free intercept and positive gain.
    x0, x1 = raw[0][0], raw[1][0]
    slope = (mt - ms) / (x1 - x0)
    intercept = ms - slope * x0
    assert abs(intercept + slope * x1 - mt) < 1e-16
    return {
        "k_u_m": k, "eV_per_u_for_display": ev_per_u, "published": published,
        "printed_input_branch_relative": branch,
        "no_deuterium": {"optical_gap_eV": gamma_gap, "trap_gap_eV": m_gap,
            "optical_minus_trap_eV": gamma_gap - m_gap,
            "relative": absolute_diff(ms, mt, ls, lt, molar[0]),
            "optical_difference_condition_number": (1 / lt + 1 / ls) / (1 / lt - 1 / ls)},
        "recoil": {"individual_eV": recoil, "raw_gap_eV": x1 - x0,
            "raw_minus_trap_gap_eV": x1 - x0 - m_gap,
            "change_of_S_minus_Si_eV": recoil["S"] - recoil["Si"]},
        "no_common_scale": {"binding_wavelength_shape": wave_shape(ms, mt, d, ls, lt, ld),
            "S_prediction_from_Si_minus_measured_eV": (si_pred_s - mt) * ev_per_u,
            "raw_photon_shape": relative_shape(ms, mt, d, *(row[0] for row in raw)),
            "corrected_table_VIII_shape": relative_shape(ms, mt, d, *(row[0] for row in binding))},
        "marginal_boxes_not_confidence_intervals": windows,
        "unrestricted_two_point_fit_to_raw": {"u_per_eV": slope, "intercept_u": intercept}
    }


def tidy(value):
    if isinstance(value, dict):
        return {key: tidy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tidy(item) for item in value]
    return float(f"{value:.11g}") if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = json.dumps(tidy(numbers()), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path = HERE / "results.json"
    if checking:
        if path.read_text(encoding="utf-8") != result:
            raise SystemExit("stored result differs")
    else:
        path.write_bytes(result.encode("utf-8"))
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
