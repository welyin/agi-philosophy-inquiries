"""Thermal path visibility and two signed force pulses on the existing frame."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calculate():
    cfg = read(HERE / "inputs.json")
    frame = read(HERE / cfg["mechanical_input"])
    thermal = read(HERE / cfg["thermal_input"])
    m = frame["node_mass_kg"]
    cal = frame["calibration"]
    force = m * cal["initial_width_accel_m_s2"] / 2
    mu = m / 4
    wr, wb = cal["rectangle_rad_s"], cal["breathing_rad_s"]
    compliance_x = (1 / wr**2 + 1 / wb**2) / (2 * m)
    omega = 1 / math.sqrt(mu * compliance_x * thermal["observed_work_ratio"])
    hbar = cfg["h_planck_J_s"] / (2 * math.pi)
    kT = thermal["boltzmann_J_per_K"] * thermal["bath_temperature_K"]
    coth = 1 / math.tanh(hbar * omega / (2 * kT))
    width = cfg["pulse_width_s"]
    timing = cfg["relative_delay_error_witness_s"]
    single_impulse = 2 * force * math.sin(omega * width / 2) / omega
    factor = coth / (4 * mu * hbar * omega)
    # Use the delay residual directly: exp(i*pi) in floating point cannot
    # certify visibility when a displacement much smaller than one ulp matters.
    def observables(error):
        impulse = 2 * single_impulse * abs(math.sin(omega * error / 2))
        return {
            "differential_impulse_N_s": impulse,
            "peak_branch_separation_m": impulse / (mu * omega),
            "displacement_energy_J": impulse**2 / (2 * mu),
            "minus_log_visibility": factor * impulse**2,
        }
    ceiling = -math.log(cfg["visibility_min"])
    target_impulse = math.sqrt(ceiling / factor)
    tolerance = (2 / omega) * math.asin(target_impulse / (2 * single_impulse))
    witness = observables(timing)
    assert math.isclose(observables(tolerance)["minus_log_visibility"], ceiling)
    assert witness["peak_branch_separation_m"] < frame["holdout"]["differential_ruler_halfwidth_m"]
    assert witness["minus_log_visibility"] > 100
    return {
        "omega_rad_s": omega,
        "mode_mass_kg": mu,
        "branch_force_difference_N": force,
        "nominal_delay_s": math.pi / omega,
        "single_rectangle_impulse_modulus_N_s": single_impulse,
        "thermal_coth": coth,
        "ideal": observables(0),
        "late_second_pulse": witness,
        "max_timing_error_for_target_in_first_lobe_s": tolerance,
        "max_peak_branch_separation_for_target_m": target_impulse / (mu * omega),
        "force_ceiling_at_1ms_for_target_N": force * math.sqrt(ceiling / witness["minus_log_visibility"]),
    }


def agrees(new, saved):
    if isinstance(new, dict):
        return new.keys() == saved.keys() and all(agrees(v, saved[k]) for k, v in new.items())
    return math.isclose(new, saved, rel_tol=2e-12, abs_tol=0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    if args.check:
        if not agrees(results, read(HERE / "results.json")):
            raise SystemExit("Stored thermal visibility or displacement differs.")
        print("3672 primary calculation passed")
    else:
        print(json.dumps(results, indent=2, allow_nan=False))
