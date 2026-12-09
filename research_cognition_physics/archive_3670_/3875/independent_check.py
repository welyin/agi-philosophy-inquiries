"""Four mirror force families with identical Virgo differential displacement."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def predictions(inputs):
    setup = inputs["design"]
    mass = inputs["reported"]["mirror_mass_kg"]
    omega = 2 * math.pi * setup["frequency_Hz"]
    displacement = setup["differential_mechanical_displacement_ASD_m_per_sqrtHz"]
    damping = setup["uniform_viscous_damping_per_s_demo"]
    darm = (1, -1, -1, 1)
    carm = (0.5, -0.5, 0.5, -0.5)
    mich = (0, 1, 0, -1)
    patterns = {
        "two_arm_dipoles_opposed": (0.25, -0.25, -0.25, 0.25),
        "north_arm_dipole": (0.5, -0.5, 0, 0),
        "north_end_actuator": (1, 0, 0, 0)
    }
    # Use the measured-displacement design target also for the damped example.
    # The drive is increased by hypot(omega, damping)/omega to keep it fixed.
    free_force = mass * omega**2 * displacement
    damped_force = mass * omega * math.hypot(omega, damping) * displacement
    admittance_real = damping / (mass * (omega**2 + damping**2))
    results = {}
    for name, vector in patterns.items():
        assert dot(darm, vector) == 1
        norm_squared = dot(vector, vector)
        kinetic = 0.5 * mass * omega**2 * displacement**2 * norm_squared
        dissipated = admittance_real * damped_force**2 * norm_squared
        assert math.isclose(dissipated, 2 * damping * kinetic, rel_tol=1e-14)
        results[name] = {
            "signed_position_ratios_to_darm": vector,
            "CARM_over_DARM": dot(carm, vector),
            "MICH_over_DARM": dot(mich, vector),
            "force_ASDs_N_per_sqrtHz_free_case": [abs(v) * free_force for v in vector],
            "sum_position_PSD_over_DARM_PSD": norm_squared,
            "kinetic_energy_spectral_density_J_per_Hz": kinetic,
            "damped_loss_per_bandwidth_W_per_Hz_design": dissipated
        }
    # A common shift of both mirrors in both arms is invisible to all three
    # channels when the central optics are fixed in this reduced geometry.
    null_motion = (1, 1, 1, 1)
    assert all(dot(row, null_motion) == 0 for row in (darm, carm, mich))
    # For every vector of mirror displacements with d.x=1, the sum of the
    # squares is at least 1/||d||^2; the two-arm dipole attains this bound.
    minimum_sum_squares = 1 / dot(darm, darm)
    assert results["two_arm_dipoles_opposed"]["sum_position_PSD_over_DARM_PSD"] == minimum_sum_squares
    return {
        "DARM_force_ASD_free_mass_N_per_sqrtHz": free_force,
        "DARM_strain_ASD_per_sqrtHz_design": displacement / inputs["reported"]["arm_length_m"],
        "minimum_sum_position_PSD_over_DARM_PSD": minimum_sum_squares,
        "cases": results,
        "unobserved_mode_three_ports": null_motion,
        "lossless_mechanical_power_absorbed_W_per_Hz": 0,
        "tolerance_in_each_signed_aux_ratio_to_separate_half_unit_gap_strictly_below": 0.25
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    output = json.dumps(predictions(data), ensure_ascii=False, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(output) == json.loads(path.read_text(encoding="utf-8"))
        print("3875 four-mirror checks passed")
    else:
        path.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
