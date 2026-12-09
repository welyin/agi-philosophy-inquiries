"""Point-Coulomb Uehling shift and a deuterium holdout with the proton radius eliminated."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def shifts(alpha, electron, muon, nucleus):
    reduced = muon * nucleus / (muon + nucleus)
    p = alpha * reduced
    d = 2 * electron / p
    points, weights = np.polynomial.legendre.leggauss(96)
    theta = (points + 1) * np.pi / 4
    angular_weight = weights * np.pi / 4
    cs = np.cos(theta)
    spectrum = d**2 * cs * np.sin(theta)**2 * (1 + cs**2/2) / (d + cs)**4
    full = 1e9 * alpha**2 * p / (3 * np.pi) * (angular_weight @ spectrum)

    # Independent spacelike loop and explicit Coulomb density form factor.
    z = np.tan(theta)
    q = p * z
    x = (points + 1) / 2
    parameter = x*(1-x)
    polarization = (2 * alpha / np.pi) * (np.log1p((q[:, None]/electron)**2 * parameter) @ (weights*parameter/2))
    form_factor = -2*z**2*(1-z**2)/(1+z**2)**4
    momentum = 1e9 * 2*alpha*p/np.pi * (angular_weight @ (polarization * form_factor / cs**2))
    contact = 1e9 * alpha**2 * p**3 / (30 * np.pi * electron**2)
    assert abs(full - momentum) < 3e-7
    return {"bohr_momentum_MeV": p, "p_over_electron": p/electron,
            "uehling_meV": full, "momentum_check_meV": momentum, "contact_meV": contact,
            "contact_over_full": contact / full}


def run():
    data = json.loads((HERE / "inputs.json").read_bytes())
    h, d = data["H"], data["D"]
    iso = data["electronic_HD"]
    kernels = {name: shifts(1/data["inverse_alpha"], data["electron_MeV"], data["muon_MeV"],
                            data[name]["nucleus_MeV"]) for name in ("H", "D")}
    for name, kernel in kernels.items():
        assert abs(kernel["uehling_meV"] - data[name]["tabulated_Uehling_meV"]) < 0.00003
    ratio = d["size_meV_fm2"] / h["size_meV_fm2"]
    other = {name: data[name]["QED_meV"] - data[name]["tabulated_Uehling_meV"] + data[name]["nuclear_meV"]
             for name in kernels}
    baseline = ratio * (h["measured_meV"] - other["H"]) + other["D"] + d["size_meV_fm2"] * iso["difference_fm2"]
    coeff = {label: kernels["D"][label] - ratio*kernels["H"][label]
             for label in ("uehling_meV", "contact_meV")}
    predicted = {label: baseline + value for label, value in coeff.items()}
    errors = [ratio*h["u_measured"], ratio*h["u_QED"], ratio*h["u_nuclear"],
              d["u_QED"], d["u_nuclear"], abs(d["size_meV_fm2"])*iso["u_fm2"]]
    residual = d["measured_meV"] - predicted["uehling_meV"]
    error = math.hypot(*errors, d["u_measured"])
    # No muonic radius input: PRad radius and the electronic isotope difference.
    ep = data["electron_scattering"]
    rp = ep["proton_radius_fm"]
    ep_error = 2*rp*math.hypot(ep["u_stat_fm"], ep["u_syst_fm"])
    external = {}
    for name in kernels:
        atom = data[name]
        size = rp**2 + (iso["difference_fm2"] if name == "D" else 0)
        size_error = math.hypot(ep_error, iso["u_fm2"] if name == "D" else 0)
        raw = other[name] + atom["size_meV_fm2"]*size
        full = raw + kernels[name]["uehling_meV"]
        external[name] = {"full_meV": full, "observed_minus_full_meV": atom["measured_meV"] - full,
                          "u_comparison_diagonal_meV": math.hypot(atom["u_measured"], atom["u_QED"],
                            atom["u_nuclear"], abs(atom["size_meV_fm2"])*size_error)}

    # Allow a free common loop strength; keep only the H profile and external sizes as calibration.
    normalized = {}
    known_h = other["H"] + h["size_meV_fm2"]*rp**2
    known_d = other["D"] + d["size_meV_fm2"]*(rp**2 + iso["difference_fm2"])
    for label in coeff:
        k = kernels["D"][label] / kernels["H"][label]
        pred_d = known_d + k*(h["measured_meV"] - known_h)
        unc = math.hypot(k*h["u_measured"], k*h["u_QED"], k*h["u_nuclear"], d["u_measured"],
                         d["u_QED"], d["u_nuclear"], d["size_meV_fm2"]*iso["u_fm2"],
                         (d["size_meV_fm2"] - k*h["size_meV_fm2"])*ep_error)
        normalized[label] = {"strength_from_H": (h["measured_meV"] - known_h) / kernels["H"][label],
                             "D_prediction_meV": pred_d, "observed_minus_prediction_meV": d["measured_meV"] - pred_d,
                             "u_comparison_diagonal_meV": unc}

    old = data["historical"]
    old_size = old["muH_rp_fm"]**2 + iso["difference_fm2"]
    historical = old["D_QED_meV"] + old["D_TPE_meV"] + old["D_size_meV_fm2"]*old_size
    historical_error = math.hypot(old["u_QED"], old["u_TPE"], old_size*old["u_size"], d["u_measured"],
                    old["D_size_meV_fm2"]*math.hypot(2*old["muH_rp_fm"]*old["u_rp"], iso["u_fm2"]))
    assert abs(coeff["contact_meV"]) < 1 and abs(coeff["uehling_meV"]) > 10
    return {"atomic_kernels": kernels, "QED_remainder_plus_nuclear_meV": other,
            "proton_radius_eliminated": {"size_ratio": ratio, "no_leading_loop_baseline_meV": baseline,
            "isotope_coefficients_meV": coeff, "D_prediction_meV": predicted, "D_measured_meV": d["measured_meV"],
            "observation_minus_full_meV": residual, "u_prediction_diagonal_meV": math.hypot(*errors),
            "u_comparison_diagonal_meV": error, "sum_comparison_widths_meV": sum(errors) + d["u_measured"],
            "leading_loop_multiplier": 1 + residual/coeff["uehling_meV"],
            "u_multiplier_diagonal": error / abs(coeff["uehling_meV"])},
            "muon_independent_external_sizes": external,
            "H_calibrated_shape_with_external_radii": normalized,
            "pre_2016": {"predicted_D_meV": historical, "observed_minus_prediction_meV": d["measured_meV"] - historical,
            "u_comparison_meV": historical_error, "residual_over_width": (d["measured_meV"] - historical)/historical_error}}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    return round(float(obj), 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(run())
    out = HERE / "results.json"
    if args.check:
        assert result == json.loads(out.read_bytes())
        print("3183 checked")
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
