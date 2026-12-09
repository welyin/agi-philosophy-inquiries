"""Independent number/spin f-sum and critical-spectrum checks. Run with --check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def first_moment(hamiltonian, observable, state):
    inner = hamiltonian @ observable - observable @ hamiltonian
    adjoint = observable.conj().T
    return float((state.conj() @ (adjoint @ inner - inner @ adjoint) @ state).real / 2)


def lattice_check():
    sites = 8
    hopping = 0.71
    rabi_energy = 1.3
    shift = np.roll(np.eye(sites), 1, axis=0)
    kinetic = hopping * np.kron(2 * np.eye(sites) - shift - shift.T, np.eye(2))
    convert = -rabi_energy / 2 * np.kron(np.eye(sites), [[0, 1], [1, 0]])
    plus = np.ones(2 * sites) / math.sqrt(2 * sites)
    max_error = 0.
    for iq in range(sites):
        q = 2 * math.pi * iq / sites
        phase = np.diag(np.exp(1j * np.arange(sites) * q))
        epsilon = 2 * hopping * (1 - math.cos(q))
        for wa, wb in [(1., 1.), (1., -1.), (0.7, -0.4), (1., 0.), (0., 1.)]:
            observable = np.kron(phase, np.diag([wa, wb]))
            expected = epsilon * (wa ** 2 + wb ** 2) / 2 + rabi_energy * (wa - wb) ** 2 / 4
            max_error = max(max_error, abs(first_moment(kinetic + convert, observable, plus) - expected))
    assert max_error < 1e-12
    return {"sites": sites, "q_values": sites, "real_weight_vectors": 5,
            "one_particle_Rabi_energy": rabi_energy, "uniform_total_m1": 0.,
            "uniform_difference_m1": rabi_energy, "all_double_commutators_pass": True}


def bogoliubov_probe(q, r):
    # hbar = m = n = K = 1, r = K + n(g - g_ab); no apparatus fit.
    kinetic = q * q / 2
    energy = math.sqrt((kinetic + 1) * (kinetic + r))
    spectral_weight = (kinetic + 1) / energy
    static = 2 * spectral_weight / energy
    assert math.isclose(static, 2 / (kinetic + r))
    return {"q": q, "inverse_spin_susceptibility_energy": r,
            "E_over_q": energy / q, "static_susceptibility": static,
            "static_fraction_above_half_q": float(energy >= 0.5 * q)}


def calculate():
    points = [bogoliubov_probe(q, r) for r in (0., 0.01) for q in (.1, .05)]
    def interaction(frequency, rabi):
        return frequency ** 2 / rabi - rabi
    source = {"rabi_Hz": 33, "rabi_reported_width_Hz": 1, "after_preparation_Hz": 129,
              "after_200_ms_Hz": 124, "each_plasma_reported_width_Hz": 3}
    inferred = [interaction(source[key], source["rabi_Hz"]) for key in
                ("after_preparation_Hz", "after_200_ms_Hz")]
    intervals = [[interaction(f - 3, 34), interaction(f + 3, 32)] for f in (129, 124)]
    return {"explicit_matrix_test": lattice_check(), "dimensionless_windows": points,
            "halving_q_static_gain": {"critical": points[1]["static_susceptibility"] /
                                      points[0]["static_susceptibility"],
                                      "detuned": points[3]["static_susceptibility"] /
                                      points[2]["static_susceptibility"]},
            "Cominotti_PRL_supplement_S1_S2": {"published_readings": source,
            "inferred_2mu_s_over_h_Hz": inferred, "separate_box_extremes_Hz": intervals,
            "timing_shift_inferred_interaction_fraction": inferred[1] / inferred[0] - 1}}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.10g}") if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3105 independent density/spin matrix, finite windows, and Rabi calibration verified")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

