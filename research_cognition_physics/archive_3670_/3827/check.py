"""Test an ion's intermediate axial energy by phase averaging and independent kicks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def phase_average(mean, cov, transfer, noise, offset, kick=0.0):
    """Use [Q,P]=i. The extra fixed-axis kick has independent random sign."""
    number = []
    for phase in (0.0, 2 * math.pi / 3, 4 * math.pi / 3):
        c, s = math.cos(phase), math.sin(phase)
        rotation = np.array([[c, -s], [s, c]])
        for sign in (-1, 1):
            shifted = mean + np.array([sign * math.sqrt(2 * kick), 0])
            d = transfer @ rotation @ shifted + offset
            v = transfer @ rotation @ cov @ rotation.T @ transfer.T + noise
            number.append((d @ d + np.trace(v) - 1) / 2)
    return float(np.mean(number))


def run(cfg):
    data, design, constants = (cfg[k] for k in ("data", "design", "constants"))
    h = constants["h_Js"]
    freq = data["axial_MHz"] * 1e6
    mass = design["mass_u_approx"] * constants["u_kg_approx"]
    x0 = math.sqrt(h / (8 * math.pi**2 * mass * freq))
    eta = 2 * math.pi * x0 / (design["local_phase_nm"] * 1e-9)
    nmax = design["all_phase_mean_exit_cap"] / design["min_transfer_gain"]
    upper_second = 2*nmax + 1 + 2*math.sqrt(nmax*(nmax+1))
    # Numerically check both moments including nonzero displacement and squeezing.
    d = np.array([0.45, -0.28])
    v = np.diag([0.3, 1.4])
    squeeze = np.diag([math.exp(0.43), math.exp(-0.43)])
    transfer = 0.9 * squeeze
    noise = (1 - 0.9**2) * np.eye(2) / 2
    offset = np.array([-0.32, 0.11])
    gain = np.trace(transfer.T @ transfer) / 2
    vacuum_out = phase_average(np.zeros(2), np.eye(2)/2, transfer, noise, offset)
    n_in = (np.trace(v) + d @ d - 1) / 2
    unit = design["added_quanta"]
    predictions = []
    for q in (0, unit, 4*unit):
        out = phase_average(d, v, transfer, noise, offset, q)
        np.testing.assert_allclose(out, vacuum_out + gain * (n_in + q), atol=1e-12)
        predictions.append(out)
    np.testing.assert_allclose(predictions[2], 4*predictions[1]-3*predictions[0])
    # Vacuum environment attenuator. Two identical exit states for every dwell phase.
    cold, warm = data["same_hold_rabi_mean"], 100*data["same_hold_rabi_mean"]
    t = cold/warm
    passive = phase_average(np.zeros(2), (warm+.5)*np.eye(2),
                            math.sqrt(t)*np.eye(2), (1-t)*np.eye(2)/2, np.zeros(2))
    assert abs(passive-cold)<1e-12
    flight = data["flight_us"]
    def rounded(x):
        return round(float(x), 9)
    return dict(
        source_recheck=dict(speed_m_s=data["separation_um"]/flight,
            duration_us=2*flight+data["hold_us"],
            sideband_minus_rabi_quanta=rounded(data["same_hold_sideband_mean"]-cold),
            ratio_to_reported_sideband_SE_only=rounded((data["same_hold_sideband_mean"]-cold)/data["same_hold_sideband_SE"]),
            ambient_quanta_in_24us=data["ambient_quanta_per_s"]*(2*flight+data["hold_us"])/1e6),
        certified_design=dict(energy_transfer_gain_floor=design["min_transfer_gain"],n_B_cap=rounded(nmax),
            energy_cap_yJ=rounded(nmax*h*freq*1e24),oscillator_length_nm=rounded(x0*1e9),
            rms_about_site_cap_nm=rounded(x0*math.sqrt(upper_second)*1e9),
            local_probe_recoil_Lamb_Dicke=rounded(eta),
            local_probe_fringe_real_floor=rounded(1-eta**2*upper_second/2),
            phase_averaged_local_probe_fringe_real_floor=rounded(1-eta**2*(2*nmax+1)/2)),
        counterexample=dict(midpoint_thermal_n=[cold,warm],return_transmissions=[1,t],
            common_exit_n=rounded(passive),hidden_energy_flow_quanta=rounded(warm-cold)),
        check_instance=dict(gain=rounded(gain),vacuum_offset=rounded(vacuum_out),
            tested_exit_means=[rounded(x) for x in predictions]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run(read("inputs.json"))
    if parser.parse_args().check:
        assert result == read("results.json")
    else:
        with (HERE/"results.json").open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(result, ensure_ascii=False))
