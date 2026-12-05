"""Three launch settings, an independently measured null momentum, and a curvature holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rule(a, b, order):
    x, w = np.polynomial.legendre.leggauss(order)
    return a + (x + 1) * (b - a) / 2, w * (b - a) / 2


def pulse(s, data):
    y = s / data["width"]
    base, skew = 1 - y*y, data["skew"]
    value = base**4 * (1 + skew*y)
    derivative = (skew*base**4 - 8*y*base**3*(1 + skew*y)) / data["width"]
    return value, derivative


def geometry(data, config):
    om = config["omega"]
    phase = om * (data["read_u"] - config["plateau_start"])
    X = math.cos(phase)
    U = config["plateau_start"] + math.tan(phase)/om
    source_focus_U = U - data["B"]/math.sqrt(2)
    # The switched source has |t|<=.4 and r<=width+.4 in flat precursor.
    upper = source_focus_U + (data["width"]+.8)/math.sqrt(2)
    assert upper < config["plateau_start"] and X > 0
    return X, upper


def readings(data, config, f, mu_limits, time_fraction=(-1., 1.)):
    width, B = data["width"], data["B"]
    X, source_end = geometry(data, config)
    amp = data["amplitude"]
    ord_ = config["quadrature_order"]
    s, ws = rule(width*time_fraction[0], width*time_fraction[1], ord_)
    mu, wm = rule(*mu_limits, ord_)
    s, mu = s[:, None], mu[None, :]
    w = B - s
    field, field_deriv = pulse(s, data)
    k_radial = (1-mu)**2/math.sqrt(2) * (field_deriv/w - mu*field/w**2)
    measure = 2*math.pi*math.sqrt(2)*w**2/(1-mu)**3
    tidal = 2*config["omega"]**2
    curved = -2*math.sqrt(tidal/f)*amp*k_radial/X
    volume_weight = ws[:, None]*wm[None, :]*measure*X**2
    spatial_norm = float(np.sum(volume_weight*curved**2))
    mean_signed = float(np.sum(volume_weight*curved)/np.sum(volume_weight))
    s_all, weights = rule(-width, width, ord_+3)
    _, first = pulse(s_all, data)
    # A separate flat source measurement uses E_source and Pz_source=0.
    k_input = amp**2 * 2*math.sqrt(2)*math.pi*float(weights @ (first**2))
    return k_input, spatial_norm, mean_signed, source_end


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".11g")) if isinstance(value, float) else value


def aperture_fraction(data, limits, order):
    """Angle-integrated null momentum including the near-field term."""
    width, B = data["width"], data["B"]
    s, weights = rule(-width, width, order+5)
    val, deriv = pulse(s, data)
    ratio = (weights @ ((val/(B-s))**2)) / (weights @ (deriv**2))
    a, b = limits
    main = b - b*b/2 - a + a*a/2
    near = b*b/2 - b**4/4 - a*a/2 + a**4/4
    return float((main + near*ratio)/2)


def predicted_signed_mean(data, cfg, f, k):
    """Integrated finite window via end amplitudes; no sampling of a curvature map."""
    width, B = data["width"], data["B"]
    lo, hi = cfg["holdout_aperture_mu"]
    x, y = np.asarray(cfg["holdout_signed_time_over_width"])*width
    X, _ = geometry(data, cfg)
    s, wg = rule(-width, width, cfg["quadrature_order"]+7)
    _, df = pulse(s, data)
    amplitude = math.sqrt(k/(2*math.sqrt(2)*math.pi * (wg @ (df**2))))
    s, wg = rule(x, y, cfg["quadrature_order"]+1)
    fv, _ = pulse(s, data)
    edge = (B-y)*pulse(y, data)[0] - (B-x)*pulse(x, data)[0]
    angular_time = math.log((1-lo)/(1-hi))*edge + (hi-lo)*(wg @ fv)
    tidal = 2*cfg["omega"]**2
    num = -4*math.pi*X*amplitude*math.sqrt(tidal/f)*angular_time
    den = (2*math.pi*math.sqrt(2)*X**2*((B-x)**3-(B-y)**3)/3
           * ((1-hi)**-2-(1-lo)**-2)/2)
    return num / den


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    fid = cfg["f_in_synthetic_preparation"]
    tidal = 2*cfg["omega"]**2
    d1, d2 = cfg["pulse_calibration"], cfg["pulse_holdout"]
    energy1, full, _, precursor1 = readings(d1, cfg, fid, (-1., 1.))
    _, cap, _, _ = readings(d1, cfg, fid, cfg["calibration_aperture_mu"])
    coverage = aperture_fraction(d1, cfg["calibration_aperture_mu"], cfg["quadrature_order"])
    calibrated = 4*tidal*energy1*coverage/cap
    assert abs(calibrated-fid) < 1.e-11
    energy2, hfull, _, precursor2 = readings(d2, cfg, fid, (-1., 1.))
    hband = cfg["holdout_aperture_mu"]
    hw = cfg["holdout_signed_time_over_width"]
    _, hcap, _, _ = readings(d2, cfg, fid, hband)
    _, _, hsigned, _ = readings(d2, cfg, fid, hband, hw)
    cap_predict = 4*tidal*energy2*aperture_fraction(d2, hband, cfg["quadrature_order"])/calibrated
    signed_predict = predicted_signed_mean(d2, cfg, calibrated, energy2)
    assert math.isclose(hcap, cap_predict, rel_tol=1.e-12)
    assert math.isclose(hsigned, signed_predict, rel_tol=1.e-12)
    assert math.isclose(4*tidal*energy2, hfull*calibrated, rel_tol=1.e-12)
    # The incoming coherent offsets need not match across the two preparations.
    # Each sign and its own blank DO share their incoming offset and occupation.
    per_launch = []
    for energy, offset in zip([energy1, energy2], cfg["incoming_displacement_units"]):
        base = 0.37 + (offset*offset)*energy
        plus = base + (1 + 2*offset)*energy
        minus = base + (1 - 2*offset)*energy
        assert abs((plus+minus)/2-base-energy) < 1.e-15
        per_launch.append([plus, base, minus])
    return rounded({"round": 2571, "inventory": "conditional synthetic example, c=hbar=1",
                    "Ruu": tidal, "calibration_K": energy1, "calibration_squared_curvature": full,
                    "finite_aperture_squared_curvature": cap, "aperture_fraction": coverage,
                    "upper_f_if_unseen_energy_unbounded": 4*tidal*energy1/cap,
                    "calibrated_f": calibrated, "second_K": energy2,
                    "second_all_squared_curvature": hfull, "second_angular_squared_curvature_predicted": cap_predict,
                    "second_angular_squared_curvature_forward": hcap, "second_finite_signed_mean_predicted": signed_predict,
                    "second_finite_signed_mean_forward": hsigned, "source_upper_U_before_0p34": [precursor1, precursor2],
                    "K_launches_plus_blank_minus_with_unknown_input": per_launch})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    target = HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == data
    else:
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("2571 OK", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
