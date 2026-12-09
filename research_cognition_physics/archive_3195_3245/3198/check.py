"""Mechanical work in a bounded strain cycle of a fixed comoving gauge mode."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def flux_cycle(frequency_ratio, impedance_ratio, angle, thermal_mean):
    before_energy = np.eye(2)
    after_energy = np.diag([frequency_ratio / impedance_ratio, frequency_ratio * impedance_ratio])
    symplectic = np.array([[0.0, 1.0], [-1.0, 0.0]])
    generator = symplectic @ after_energy
    assert np.allclose(generator @ generator, -frequency_ratio**2 * before_energy)
    evolution = np.cos(angle) * np.eye(2) + np.sin(angle) * generator / frequency_ratio
    assert np.isclose(np.linalg.det(evolution), 1.0)
    initial_covariance = np.eye(2) / 2
    final_covariance = evolution @ initial_covariance @ evolution.T
    occupation = (np.trace(final_covariance) - 1) / 2
    analytic = ((impedance_ratio - 1 / impedance_ratio) * np.sin(angle) / 2)**2
    assert np.isclose(occupation, analytic)
    # Work of each jump is <H_after-H_before> in the unmodified state.
    switch_work = np.trace((after_energy-before_energy) @ initial_covariance)/2
    return_work = np.trace((before_energy-after_energy) @ final_covariance)/2
    assert np.isclose(switch_work + return_work, occupation)
    return {key:round(float(value), 10) for key, value in {
        "electric_gap_ratio": after_energy[1,1], "magnetic_gap_ratio": after_energy[0,0],
        "single_jump_quanta_above_new_vacuum": (impedance_ratio+1/impedance_ratio-2)/4,
        "returned_vacuum_mean_number": occupation,
        "returned_nonvacuum_probability": 1-1/np.sqrt(1+occupation),
        "inward_work_over_hbar_omega0": switch_work,
        "return_work_over_hbar_omega0": return_work,
        "thermal_excess_work_over_hbar_omega0": (2*thermal_mean+1)*occupation,
    }.items()}


def many_body_check():
    # An actual compact system for the exact single-scale thermodynamic identity.
    # K4,4 is the eight-state unit-flux sector found on the original 16-spin box.
    h = np.zeros((8,8))
    h[:4,4:] = -1
    h[4:,:4] = -1
    levels = np.linalg.eigvalsh(h)
    volume, temperature, gamma = 1.03, 1.4, 3.0
    def sample(v, t):
        g = v**-gamma
        E = g * levels
        w = np.exp(-(E-E.min()) / t)
        w /= np.sum(w)
        average = w @ E
        return gamma*average/v, w @ (E-average)**2 / t**2
    p, c = sample(volume, temperature)
    eps = 1e-5
    numerical = volume * (sample(volume, temperature+eps)[0]
                          - sample(volume, temperature-eps)[0]) / (2*eps*c)
    assert abs(numerical - gamma) < 1e-8 and np.isfinite(p)
    return round(float(numerical), 7)


def calculate(data):
    base = json.loads((HERE / data["preceding_flux_material"]).read_bytes())
    box = base["long_box_in_a"]
    speed = base["Pace_ED_velocity_over_ag_hbar"][0]
    w0 = 2*np.pi*speed/box[2]
    ratio = data["angular_frequency_ratio"]
    phase = np.pi * data["cycle_phase_rad_over_pi"]
    rows = [flux_cycle(ratio, z, phase, data["initial_thermal_mean"])
            for z in data["impedance_ratios"]]
    return {"phase_plateau_time_hbar_over_g":round(float(phase/(ratio*w0)), 9),
            "initial_mode_energy_in_g":round(float(w0), 9),
            "material_velocity_ratio":round(float(ratio*data["volume_ratio"]**(1/3)), 9),
            "rows":rows, "finite_box_gruneisen_test":many_body_check()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert actual == json.loads((HERE/"results.json").read_bytes())
    else:
        print(json.dumps(actual, indent=2))
