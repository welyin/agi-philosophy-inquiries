"""Independent receiver control audit. No external packages or remote I/O."""
import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate(inputs):
    raw = inputs["reported"]
    test = inputs["review_choices"]
    mass_s = raw["gold_source_kg"]
    mass_t = raw["gold_test_kg"]
    omega_s = math.tau * raw["source_stage_mode_Hz"]
    omega_t = math.tau * raw["test_mode_Hz"]
    gamma_s = omega_s / raw["source_stage_quality"]
    gamma_t = math.tau * raw["test_linewidth_Hz"]
    base = raw["base_motion_m_approx_windowed"]
    inertial = mass_t * omega_t**2
    required_anchor = test["nominal_receiver_force_N"] / inertial
    bypass = required_anchor / base
    stages_db = raw["model_source_isolation_dB"] + raw["model_test_isolation_dB"]
    modeled_anchor = base * 10 ** (-stages_db / 20)
    control_bound = test["prospective_control_force_bound_N"] / (
        inertial * test["planned_base_control_m"]
    )

    hbar = test["h_J_s"] / math.tau
    x_s = math.sqrt(hbar / (2 * mass_s * omega_s))
    x_t = math.sqrt(hbar / (2 * mass_t * omega_t))
    stiffness = 2 * test["G_m3_kg_s2"] * mass_s * mass_t / (
        test["ideal_spherical_pair_distance_floor_m"] ** 3
    )
    g = stiffness * x_s * x_t / hbar
    # Integer densities in twice-density units. Basis 00, 01, 10, 11.
    mixture = [[int(i == j and i in (0, 3)) for j in range(4)] for i in range(4)]
    coherent = [[int(i in (0, 3) and j in (0, 3)) for j in range(4)] for i in range(4)]
    def receiver(state):
        return [[sum(state[2*s+a][2*s+b] for s in range(2)) / 2
                 for b in range(2)] for a in range(2)]
    def xx(state):
        return sum(state[i][3-i] for i in range(4)) / 2
    assert receiver(mixture) == receiver(coherent)
    assert (xx(mixture), xx(coherent)) == (0, 1)
    assert modeled_anchor < required_anchor and control_bound < bypass
    return {
        "support_path": {
            "base_to_equivalent_force_N_per_m": inertial,
            "required_receiver_anchor_m": required_anchor,
            "mimic_bypass_amplitude": bypass,
            "mimic_bypass_loss_dB": -20 * math.log10(bypass),
            "modeled_series_anchor_m": modeled_anchor,
            "modeled_series_equivalent_force_N": inertial * modeled_anchor,
            "planned_control_if_null_bound_on_transfer": control_bound,
            "planned_control_if_null_bound_at_usual_drive_N": inertial * control_bound * base
        },
        "conditional_two_sphere_two_mode_benchmark": {
            "source_zpf_upper_m": x_s, "test_zpf_upper_m": x_t,
            "mutual_stiffness_upper_N_per_m": stiffness,
            "g_upper_s_inv": g, "g_over_two_pi_upper_Hz": g/math.tau,
            "C_pair_upper": 4 * g**2 / (gamma_s * gamma_t),
            "mechanical_modes_detuning_Hz": (omega_s - omega_t) / math.tau,
            "receiver_mean_occupation_thermal_model": 1 / math.expm1(
                hbar * omega_t / (test["k_B_J_K"] * raw["test_mode_K"])),
        },
        "source_phase_identifiability_counterexample": {
            "receiver_mixture": receiver(mixture), "receiver_superposition": receiver(coherent),
            "joint_XX_mixture": xx(mixture), "joint_XX_superposition": xx(coherent)
        }
    }


def close_tree(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close_tree(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(close_tree(v, w) for v, w in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-12, abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    if args.source_archive:
        with tarfile.open(args.source_archive) as ar:
            for name, expected in inputs["source_members_sha256"].items():
                if hashlib.sha256(ar.extractfile(name).read()).hexdigest() != expected:
                    raise SystemExit(f"Source member mismatch: {name}")
    computed = calculate(inputs)
    dest = HERE/"independent_results.json"
    if args.check:
        if not close_tree(computed, json.loads(dest.read_text(encoding="utf-8"))):
            raise SystemExit("3840 independent result mismatch")
        print("3840 independent controls, benchmarks and source-phase counterexample PASS")
    else:
        dest.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
