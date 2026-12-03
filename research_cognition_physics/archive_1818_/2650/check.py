"""Retarded weak scalar signal from a smooth recoil and its radiated four-momentum."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def gauss(a, b, points=32):
    q, w = np.polynomial.legendre.leggauss(points)
    return a + (b-a) * (q+1)/2, (b-a)*w/2


def trajectory(cfg):
    eta = math.log1p(2 * cfg["photon_energy"] / cfg["mirror_mass"])
    width = cfg["proper_kick_duration"]
    sigma, weights = gauss(0, 1)
    rapidity = eta * sigma**2 * (3-2*sigma)
    accel = eta * (6*sigma - 6*sigma**2) / width
    time_span = width * np.dot(weights, np.cosh(rapidity))
    shift = width * np.dot(weights, np.sinh(rapidity))
    return eta, time_span, shift, rapidity, accel, width*weights


def signal(t, mu, start, cfg, traj):
    eta, span, zf, *_ = traj
    radius = cfg["unit_station_radius"]
    x, y = mu*radius, radius*math.sqrt(1-mu**2)
    if t < start + radius:
        return 1.
    tf = start + span
    assert t > tf + math.hypot(x-zf, y), "gate overlaps the unresolved kick"
    speed, gamma = math.tanh(eta), math.cosh(eta)
    z = lambda ts: zf + speed*(ts-tf)
    # Solve the emission-null condition. Compare with the boosted stationary potential.
    lo, hi = tf, t
    for _ in range(60):
        ts=(lo+hi)/2
        if ts + math.hypot(x-z(ts),y) < t:
            lo = ts
        else:
            hi = ts
    dx = x-z((lo+hi)/2)
    ret = radius / (gamma * (math.hypot(dx, y) - speed*dx))
    moving = radius / math.hypot(gamma*(x-z(t)), y)
    assert math.isclose(ret, moving, rel_tol=1e-13)
    return ret


def radiated(cfg, traj):
    eta, _, _, rapidity, accel, weights = traj
    gamma, gv = np.cosh(rapidity), np.sinh(rapidity)
    mu, omega_w = gauss(-1, 1, 48)
    w = gamma[:,None] - gv[:,None]*mu
    wprime = accel[:,None]*(gv[:,None] - gamma[:,None]*mu)
    outgoing = wprime**2 / w**5
    e_angular = np.dot(weights, outgoing @ (omega_w/2))
    p_angular = np.dot(weights, outgoing @ (omega_w*mu/2))
    # q^2/(4 pi) = K*M*R and the angular average supplies 1/3.
    scale = cfg["calibrated_alpha2_M_over_4piR"]*cfg["mirror_mass"]*cfg["unit_station_radius"]
    energy = scale * np.dot(weights, accel**2 * gamma) / 3
    momentum = scale * np.dot(weights, accel**2 * gv) / 3
    assert np.allclose([energy,momentum], scale*np.array([e_angular,p_angular]), rtol=5e-13, atol=1e-16)
    assert 0 < momentum < energy < .001*cfg["photon_energy"]
    return {"energy":round(energy,13), "x_momentum":round(momentum,13),
            "fraction_of_photon_energy":round(energy/cfg["photon_energy"],12)}


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    traj = trajectory(cfg)
    scale = cfg["calibrated_alpha2_M_over_4piR"]
    begin, end = cfg["emission_time_window"]
    times, weights = gauss(begin,end)
    records = {}
    for mu in cfg["cosines"]:
        def contrast(t, start):
            return -scale*(signal(t, mu, start, cfg, traj)-signal(t, -mu, start, cfg, traj))
        e, l = cfg["early_start"], cfg["late_start"]
        assert contrast(cfg["prearrival_read_time"], e) == contrast(cfg["prearrival_read_time"], l) == 0
        early = float(np.dot(weights, [contrast(t, e) for t in times])/(end-begin))
        late = float(np.dot(weights, [contrast(t, l) for t in times])/(end-begin))
        assert early < -2*cfg["route_error_per_model_in_log_ratio"] and late == 0
        records[str(mu)]={"early_log_frequency_ratio": round(early,13),
                          "late_log_frequency_ratio": 0, "early_in_calibration_units":round(early/scale,9)}
    angular_ratio = records["0.75"]["early_in_calibration_units"]/records["0.5"]["early_in_calibration_units"]
    return {"two_station_receivers":records, "angle_holdout_ratio":round(angular_ratio,9),
            "past_front_at_equal_radius":cfg["early_start"]+cfg["unit_station_radius"],
            "static_clock_calibration_R_to_2R":-scale/2, "radiation":radiated(cfg,traj),
            "flat_mirror_recoil_rapidity":round(traj[0],12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=run()
    path=HERE/"results.json"
    if args.check:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2650 main",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
