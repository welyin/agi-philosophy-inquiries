"""Affine scalar and tensor radiation with the orbit calibrated before period decay."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PI = math.pi


def enhancements(e):
    d = (1 - e**2)**3.5
    return ((1 + 13*e**2/4 + 7*e**4/16)/d,
            (1 + 73*e**2/24 + 37*e**4/96)/d)


def integrate(e):
    """GM=mu=a=1, scalar G/c^5 and tensor G/c^5 factored out."""
    phase = (np.arange(1024) + 0.5) * 2*PI/1024
    time_weight = 1 - e*np.cos(phase)
    zero = np.zeros_like(phase)
    r = np.stack([np.cos(phase) - e, np.sqrt(1-e**2)*np.sin(phase), zero], axis=1)
    v = np.stack([-np.sin(phase), np.sqrt(1-e**2)*np.cos(phase), zero], axis=1)/time_weight[:, None]
    rr = np.linalg.norm(r, axis=1)[:, None]
    accel = -r/rr**3
    jerk = -v/rr**3 + 3*r*np.sum(r*v, axis=1)[:, None]/rr**5
    outer = lambda a, b: np.einsum("ti,tj->tij", a, b)
    i3 = outer(jerk, r) + outer(r, jerk) + 3*(outer(accel, v) + outer(v, accel))
    trace = np.trace(i3, axis1=1, axis2=2)
    stf = i3 - trace[:, None, None]*np.eye(3)/3
    source_dot = -np.sum(v*accel, axis=1)
    scalar = 0.
    cosines, weights = np.polynomial.legendre.leggauss(4)
    for z, w in zip(cosines, weights):
        for az in np.arange(12)*2*PI/12:
            n = np.array([np.sqrt(1-z*z)*np.cos(az), np.sqrt(1-z*z)*np.sin(az), z])
            wave = source_dot + .5*np.einsum("i,tij,j->t", n, i3, n)
            scalar += w/24*np.mean(time_weight*wave**2)
    mono = np.mean(time_weight*(source_dot + trace/6)**2)
    tensor = np.mean(time_weight*np.sum(stf**2, axis=(1, 2)))/5
    fs, ft = enhancements(e)
    assert abs(scalar - 16*fs/15) < 1e-11
    assert abs(tensor - 32*ft/5) < 1e-11
    assert abs(scalar - tensor/6 - mono) < 1e-11
    return {"e": e, "scalar_power": scalar, "tensor_power": tensor, "scalar_monopole_power": mono}


def edge(P_day, xA, xB, e):
    X = xA + xB
    n = 2*PI/(P_day*86400)
    eta = xA*xB/X**2
    fs, ft = enhancements(e)
    base = 32*PI/5*eta*(n*X)**5 * 1e12
    return base*fs, 6*base*ft


def geometry(P_day, xA, xB, e, spin, k):
    scalar, tensor = edge(P_day, xA, xB, e)
    cotmax = k*spin/(2*PI*(xA+xB)*(1-e))
    smin = 1/math.sqrt(1+cotmax**2)
    return {"max_radius_LC": k, "minimum_folded_i_deg": math.degrees(math.asin(smin)),
            "upper_scalar_decay_1e12": scalar/smin**5, "upper_tensor_decay_1e12": tensor/smin**5}


def binary(d, ks, tsun):
    names = ["P_day", "xA_s", "xB_s", "e"]
    keys = ["P_day_width", "xA_width_s", "xB_width_s", "e_width"]
    p, xA, xB, e = [d[t] for t in names]
    spin = 1/d["B_spin_frequency_Hz"]
    scalar, tensor = edge(p, xA, xB, e)
    obs = -d["intrinsic_Pdot_1e12"]
    reqsin = (scalar/obs)**.2
    kreq = math.sqrt(reqsin**-2-1)*2*PI*(xA+xB)*(1-e)/spin
    windows = [geometry(p, xA, xB, e, spin, k) for k in ks]
    smax = max(geometry(*params, spin, 1)["upper_scalar_decay_1e12"]
               for params in itertools.product(*[(d[k]-d[w], d[k]+d[w]) for k,w in zip(names, keys)]))
    frac = smax/(obs - d["intrinsic_width_1e12"])
    gm = (2*PI/(p*86400))**2*(xA+xB)**3/tsun
    return {"B_spin_s": spin, "edge_sin1_scalar_tensor_decay_1e12": [scalar, tensor],
            "edge_newtonian_total_mass_solar": gm, "scalar_to_tensor_energy_ratio": scalar/tensor,
            "roemer_velocity_edge_c": 2*PI*(xA+xB)/(p*86400),
            "windows_central_inputs": windows, "required_folded_i_scalar_deg": math.degrees(math.asin(reqsin)),
            "required_total_mass_solar_if_all_decay_scalar": gm/reqsin**3,
            "minimum_absorber_radius_LC_if_all_decay_scalar": kreq,
            "max_scalar_decay_1e12_at_reported_endpoint_corners": smax,
            "corner_max_fraction_intrinsic_at_1LC": frac,
            "minimum_remaining_decay_1e12_at_corners": obs-d["intrinsic_width_1e12"]-smax}


def white_dwarf(d, tsun):
    def rates(m, n):
        total = m+n
        eta = m*n/total**2
        scalar = 32*PI/5*eta*(tsun*total*2*PI/d["P_s"])**(5/3)*1e12
        return scalar, 6*scalar
    m, n = d["primary_mass_solar"], d["secondary_mass_solar"]
    v, w = d["primary_width_solar"], d["secondary_width_solar"]
    low, high = rates(m-v, n-w)[0], rates(m+v, n+w)[0]
    epoch, t_day, err_day = np.array(d["table_II_McD_only"]).T
    orbit = epoch - epoch.mean()
    scaled = orbit/10000
    design = np.stack((np.ones_like(scaled), scaled, scaled**2), axis=1)
    secerr = err_day*86400
    design_w = design/secerr[:, None]
    residual_s = (t_day - t_day.mean())*86400 - orbit*d["P_s"]
    fit = np.linalg.lstsq(design_w, residual_s/secerr, rcond=None)[0]
    covariance = np.linalg.inv(design_w.T @ design_w)
    curvature_unit = 2e12/(d["P_s"]*10000**2)
    timing = {"McD_only_9_groups_Pdot_1e12": fit[2]*curvature_unit,
              "formal_width_1e12_independent_rows": np.sqrt(covariance[2, 2])*curvature_unit,
              "chi_squared_6dof": np.sum(((design@fit - residual_s)/secerr)**2)}
    return {"central_scalar_tensor_decay_1e12": rates(m, n), "scalar_mass_window_1e12": [low, high],
            "eclipse_refit": timing,
            "shortfall_at_favorable_reported_endpoints_1e12": -d["observed_Pdot_1e12"]-d["observed_width_1e12"]-high}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [tidy(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 9)
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    d = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    out = tidy({"kepler_angular_quadrature": [integrate(e) for e in d["validation_eccentricities"]],
                "double_pulsar": binary(d["double_pulsar"], d["comparison_absorber_radius_in_light_cylinders"], d["solar_GM_over_c3_s"]),
                "J0651": white_dwarf(d["white_dwarf_J0651_2012"], d["solar_GM_over_c3_s"])})
    path = ROOT / "results.json"
    if args.check:
        if out != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3128 main mismatch")
        print("3128 main OK")
    else:
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
