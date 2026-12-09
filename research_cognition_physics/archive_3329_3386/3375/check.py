"""Signed Stark-motion summaries and a finite-hold circular-exchange prediction."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def hold(branch, cycles, cfg, steps_per_cycle):
    # y is separation in units of r0, u is laboratory time times trap angular frequency.
    r0 = cfg["spectroscopic_distance_um"] * 1e-6
    mu = cfg["approx_Rb87_mass_kg"] / 2
    omega = 2 * math.pi * cfg["trap_kHz"] * 1e3
    angle = math.radians(cfg["hold_angle_deg"])
    c3 = cfg["h_J_s"] * cfg["hydrogenic_C3_over_h_GHz_um3"] * 1e-9
    v0 = branch * c3 * (3 * math.cos(angle)**2 - 1) / r0**3
    recoil = 3 * v0 / (mu * (omega * r0)**2)

    def acceleration(y):
        return 1 - y + recoil / y**4

    n = round(cycles * steps_per_cycle)
    dt = 2 * math.pi * cycles / n
    y, velocity = 1.0, 0.0
    for _ in range(n):
        velocity += dt * acceleration(y) / 2
        y += dt * velocity
        velocity += dt * acceleration(y) / 2

    trap_and_motion = mu * (r0 * omega)**2 * (velocity**2 + (y-1)**2) / 2
    switches = v0 * (1 - y**-3)
    return {"hold_us": cycles * 1e3 / cfg["trap_kHz"],
            "initial_force_yN": 3 * v0 / r0 * 1e24,
            "end_separation_change_nm": (y-1) * r0 * 1e9,
            "end_relative_speed_mm_s": r0 * omega * velocity * 1e3,
            "post_release_motion_amplitude_nm": r0 * math.hypot(y-1,velocity) * 1e9,
            "trap_plus_kinetic_over_h_kHz": trap_and_motion / cfg["h_J_s"] / 1e3,
            "on_off_work_over_h_kHz": switches / cfg["h_J_s"] / 1e3}


def packet_hold(sign, cfg, order):
    # Independent thermally distributed initial positions and velocities in harmonic traps.
    r0 = cfg["spectroscopic_distance_um"] * 1e-6
    omega = 2 * math.pi * cfg["trap_kHz"] * 1e3
    mu = cfg["approx_Rb87_mass_kg"] / 2
    sigma = math.sqrt(2) * cfg["assumed_single_particle_rms_for_sensitivity_um"] * 1e-6 / r0
    force = hold(sign, cfg["hold_cycles"][0], cfg, 2000)["initial_force_yN"] * 1e-24
    recoil = force / (mu * omega**2 * r0)
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    y, v = np.meshgrid(1 + math.sqrt(2)*sigma*nodes, math.sqrt(2)*sigma*nodes)
    weights = np.outer(weights,weights) / np.pi
    dt = math.pi / 2000
    for _ in range(2000):
        v += (1-y+recoil/y**4) * dt/2
        y += v*dt
        v += (1-y+recoil/y**4) * dt/2
    x_nm = (y-1) * r0 * 1e9
    mean = float(np.sum(x_nm*weights))
    rms = float(np.sqrt(np.sum((x_nm-mean)**2*weights)))
    return {"mean_displacement_nm":mean, "centered_rms_nm":rms}


def evaluate(cfg):
    a,b,m = cfg["signed_motion_um"]
    ea,eb,em = cfg["motion_se_um"]
    # Only diagonal errors are available from the caption; no joint likelihood is released here.
    residual = a + 2*b
    magic_pred = (a + 2*b)/3
    rabi = math.sqrt(2)*cfg["single_rabi_kHz"]
    result = {"stark_angular_check_um": {
                  "axial_prediction_from_transverse": -2*b, "axial_observed": a,
                  "axial_residual": residual, "se_diagonal": math.hypot(ea,2*eb),
                  "zero_magic_observed_in_se": m/em,
                  "magic_holdout_with_common_offset": magic_pred,
                  "magic_observed_minus_prediction": m-magic_pred,
                  "magic_residual_se_diagonal": math.sqrt(em**2+(ea**2+4*eb**2)/9)},
              "collective_preparation_kHz": {"prediction":rabi,
                  "observed":cfg["pair_rabi_kHz"],
                  "residual_se_diagonal": math.hypot(math.sqrt(2)*cfg["single_rabi_se_kHz"],cfg["pair_rabi_se_kHz"])},
              "finite_exchange_hold": {}}
    for cycles in cfg["hold_cycles"]:
        outcomes = {}
        for label, sign in (("symmetric",1), ("antisymmetric",-1)):
            row = hold(sign, cycles, cfg, cfg["integration_steps_per_cycle"])
            fine = hold(sign, cycles, cfg, 2 * cfg["integration_steps_per_cycle"])
            assert abs(fine["end_separation_change_nm"]-row["end_separation_change_nm"]) < 0.0001
            assert abs(row["trap_plus_kinetic_over_h_kHz"]-row["on_off_work_over_h_kHz"]) < 0.0001
            outcomes[label] = row
        outcomes["symmetric_minus_antisymmetric_nm"] = (outcomes["symmetric"]["end_separation_change_nm"] -
                                                        outcomes["antisymmetric"]["end_separation_change_nm"])
        result["finite_exchange_hold"][str(cycles)] = outcomes
    result["half_cycle_packet_sensitivity"] = {}
    for label, sign in (("symmetric",1), ("antisymmetric",-1)):
        packet = packet_hold(sign,cfg,7)
        reference = packet_hold(sign,cfg,10)
        assert max(abs(packet[k]-reference[k]) for k in packet) < 1e-5
        result["half_cycle_packet_sensitivity"][label] = packet
    return result


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a:
            verify(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result = evaluate(inputs)
    target = HERE/"results.json"
    if args.check:
        verify(result, json.loads(target.read_text(encoding="utf8")))
        print("3375 source, finite hold and switching work verified")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf8")
