"""Work-compensated Wilson hops and radar in a massive static shell's proper time."""
import argparse
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 80
HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE / file).read_text(encoding="utf-8-sig"), parse_float=D)


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["interior"])
    r = D(cfg["station_areal_radius_m"])
    width = D(cfg["radial_port_sensitivity_width_m"])
    energy = D(cfg["shell_proper_energy_GeV"])
    cal = read(cfg["units"])
    c, hbar = D(cal["physical_light_speed_m_s"]), D(cal["hbar_GeV_s"])
    ell = hbar * c / D(read(cfg["planck"])["planck_energy_GeV"]) ** 2
    mu0 = D(old["example_schwarzschild_radius_m"])
    root_minus = (1 - mu0 / r).sqrt()
    root_plus = root_minus - ell * energy / r
    mu = r * (1 - root_plus ** 2)
    gain = (mu - mu0) / (2 * ell)
    ratio = (1 / (root_plus * root_minus) - 1) / 4
    assert 0 < ratio < 1 and 0 < gain < energy
    eta = (1 - mu / (r + width)).sqrt() / root_plus - 1
    out = {"exterior_schwarzschild_radius_m": mu, "adm_increment_GeV": gain,
           "shell_proper_minus_adm_GeV": energy - gain,
           "surface_pressure_over_surface_energy": ratio,
           "lapse_minus_one": root_plus - 1, "exterior_relative_lapse_span": eta,
           "local_storage_duration_min_s_for_long_trial": None, "trials": {}, "hops": {}}
    for key, trial in read(cfg["radial_baselines"])["trials"].items():
        length = D(trial["baseline_km"]) * 1000
        r2 = r + length
        lapse2 = (1 - mu / r2).sqrt()
        dt = 2 * root_plus * (length + mu * ((r2 - mu) / (r - mu)).ln()) / c
        out["trials"][key] = {"radar_proper_s": dt, "shift_from_flat_s": dt - 2 * length / c,
                              "outward_frequency_fractional_loss": 1 - root_plus / lapse2}
    out["local_storage_duration_min_s_for_long_trial"] = out["trials"]["17"]["radar_proper_s"]
    mat = read(cfg["trimer_action"])
    ledger = read(cfg["trimer_ledger"])
    spectral = read(cfg["dispersions"])
    g, bind = D(mat["g"]), D(mat["bind"])
    tick, e_flux = D(mat["unit"]), D(mat["lambda"])
    mom = D(spectral["momentum_abs_GeV"])
    tau = D(ledger["three_hop_duration_seconds"]) / 3
    for name, charges in mat["flavor_codes"].items():
        fs = ledger["all_sectors"][name]
        flux = fs["em_flux_units"]
        ticks = fs["source_work_ticks_during_xy"]
        cost_colour = [D(0), 4 * D(mat["kappa"]) / 3, 4 * D(mat["kappa"]) / 3, D(0)]
        dets, eps = [], []
        for j, charge in enumerate(charges):
            m = D(spectral["masses_GeV"]["u" if abs(charge) == 2 else "d"])
            move = (mom ** 2 + m ** 2).sqrt()
            dc = cost_colour[j + 1] - cost_colour[j]
            dq = e_flux * (flux[j + 1] ** 2 - flux[j] ** 2)
            assert dc + dq - bind * j == -(ticks[j + 1] - ticks[j]) * tick
            detuning = eta * (move + abs(dc) + abs(dq) + bind * j)
            eps.append(tau / hbar * (g * eta + detuning / 2))
            dets.append(detuning)
        bound = sum(eps)
        out["hops"][name] = {"proper_time_s": 3 * tau, "work_ticks": ticks,
                             "detuning_upper_GeV": dets,
                             "fixed_sector_channel_half_distance_upper": bound,
                             "all_three_transfer_leakage_upper": bound ** 2}
    return out


def numbers(v):
    if isinstance(v, dict):
        return {k: numbers(x) for k, x in v.items()}
    if isinstance(v, list):
        return [numbers(x) for x in v]
    if isinstance(v, D):
        return float(v)
    return v


def compare(v, w):
    if isinstance(v, dict):
        assert v.keys() == w.keys()
        for k in v:
            compare(v[k], w[k])
    elif isinstance(v, list):
        assert len(v) == len(w)
        for x, y in zip(v, w):
            compare(x, y)
    else:
        assert math.isclose(v, w, rel_tol=2e-12, abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    res = numbers(calculate())
    path = HERE / "results.json"
    if args.check:
        compare(res, json.loads(path.read_text(encoding="utf-8")))
        print("2875 closed shell, bound-source receiver and radar PASS")
    else:
        path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
