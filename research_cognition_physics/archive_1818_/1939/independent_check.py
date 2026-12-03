"""Chlorine holdouts after eliminating a common offset and the optical scale."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


# x = neutral M[A]+M[1H]-M[A+1], in u. g = recoil-corrected energy in eV.
# Source order: 29Si, 33S, 36Cl. All comparisons use the original-era constants.
GAMMA = [(8473595.7, 5.0), (8641639.8, 3.3), (8579794.5, 4.8)]
TRAIN = [(0.00825690198, 0.00000000024), (0.00843729682, 0.00000000030)]
UC2 = (931494.043, 0.080)                 # keV / u, CODATA 2002
C3_MINUS_CLH = (0.023322239, 1.5 * 0.000000034)  # Smith; AME error multiplier
ARGON = (35.967545105, 0.000000029)       # original SMILETRAP relative mass
QP = (8506.1, 0.5)                        # 1972 proton Q, AME input (keV)
D_MINUS_HH = (-0.00154828629, 0.00000000040)
PHOTON_LINES = [[3538966.3, 4933946.3],
                [840974.08, 2379557.6, 5420525.5],
                [517069.62, 1951126.47, 6110980.2]]
TRANSITION_LINES = [[3539198.3, 4934397.4], [840985.60, 2379649.8, 5421003.9],
                    [517073.61, 1951183.30, 6111537.6]]


def interpolate(si, sulfur, cl, mass_si, mass_s):
    t = (cl - si) / (sulfur - si)
    return mass_si + t * (mass_s - mass_si)


def outputs(si, sulfur, cl, mass_si, mass_s, u, doublet, ar, proton_q, d_offset):
    x = interpolate(si, sulfur, cl, mass_si, mass_s)
    beta_q = (36 - doublet - ar - x) * u
    # Ground-state electron endpoint, neutral-atom Q with recoil only.
    electron_mass = 510.99895
    daughter_mass = ar * u
    endpoint = beta_q * (2*daughter_mass + beta_q) / (2*(daughter_mass + beta_q + electron_mass))
    return {"predicted_H_plus_35Cl_minus_36Cl_u": x, "atomic_beta_Q_keV": beta_q,
            "beta_endpoint_recoil_only_keV": endpoint, "Qp_minus_beta_Q_keV": x * u,
            "predicted_beta_Q_from_1972_proton_capture_keV": proton_q - x * u,
            "predicted_d_p_keV": (x + d_offset) * u}


def calculate():
    inputs = GAMMA + TRAIN + [UC2, C3_MINUS_CLH, ARGON, QP, D_MINUS_HH]
    centers = [center for center, width in inputs]
    mid = outputs(*centers)
    ranges = {}
    for widths in (1, 2):
        vertices = [outputs(*p) for p in itertools.product(
            *[(c - widths*w, c + widths*w) for c, w in inputs])]
        ranges[str(widths)] = {k: [min(v[k] for v in vertices), max(v[k] for v in vertices)]
                               for k in mid}
    g = centers[:3]
    x1, x2 = centers[3:5]
    t = (g[2]-g[0])/(g[1]-g[0])
    assert abs(interpolate(*(1.2*y-344000 for y in g), x1, x2)-mid["predicted_H_plus_35Cl_minus_36Cl_u"]) < 1e-16
    raw = [sum(lines) for lines in PHOTON_LINES]
    line_sums = [sum(lines) for lines in TRANSITION_LINES]
    recoil = [q-v for q, v in zip(line_sums, raw)]
    # Sensitivity to a COMMON error in measured *photon* energies. For a
    # leading quadratic recoil term k^2 R, divide all three restored sums by k.
    raw_scale = {str(k): interpolate(*(x+k*y for x, y in zip(raw, recoil)), x1, x2)
                 for k in (.99, 1, 1.01)}
    displacement = {k: (value-raw_scale["1"])*UC2[0]*1000 for k, value in raw_scale.items()}
    t_wavelength = ((1/.144507180-1/.146318275)/(1/.143472991-1/.146318275))
    assert abs(t_wavelength - t) < 1e-6
    return {"t_from_corrected_binding_energies": t, "t_from_inverse_binding_wavelengths": t_wavelength,
            "central": mid, "componentwise_boxes_not_confidence_intervals": ranges,
            "photon_line_sums_eV": raw, "recoil_corrected_line_sums_eV": line_sums,
            "recoil_restored_by_species_eV": recoil, "sensitivity_to_common_raw_scale_eV": displacement,
            "beta_recoil_keV": mid["atomic_beta_Q_keV"] - mid["beta_endpoint_recoil_only_keV"],
            "observed_beta_endpoints_keV_1967_2019": [[708.7,.6],[709.7,3.7]],
            "observed_d_p_keV_1964": [6360,8],
            "chlorine_stable_mass_1967_residual_keV": 708.7 - mid["beta_endpoint_recoil_only_keV"],
            "allowed_extra_chlorine_energy_shift_atomic_convention_keV": {
                key: [box["atomic_beta_Q_keV"][0]-(708.7+int(key)*.6),
                      box["atomic_beta_Q_keV"][1]-(708.7-int(key)*.6)] for key, box in ranges.items()},
            "wrong_to_treat_AME2020_as_independent_capture_input_keV": [8579.7945,.0048],
            "later_direct_trap_proposal": "https://meetings-archive.aps.org/dnp/2025/n14/7/",
            "sources": ["https://doi.org/10.1038/4381096a","https://doi.org/10.1103/PhysRevC.73.044303",
                        "https://doi.org/10.1103/PhysRevC.4.22","https://doi.org/10.1238/Physica.Regular.067a00276",
                        "https://doi.org/10.1016/0375-9474(67)90375-2","https://doi.org/10.1016/0375-9474(72)90996-7",
                        "https://doi.org/10.1088/1674-1137/abddb0","https://doi.org/10.1016/j.nima.2019.162384"]}


def normalize(value):
    if isinstance(value, float):
        return float(f"{value:.12g}")
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    wire = (json.dumps(normalize(calculate()), indent=2, sort_keys=True) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if dest.read_bytes() != wire:
            raise SystemExit("archived chlorine results differ")
    else:
        dest.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])
