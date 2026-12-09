"""Closed finite bath and dynamic stiffness checks for round 3074."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def adiabatic_energy_offset(bath_modes, energy, splitting):
    """Return internal reservoir energy above the unsplit pair level."""
    def volume_ratio(x):
        return ((x + splitting) / energy) ** bath_modes / 2 + (
            (x - splitting) / energy
        ) ** bath_modes / 2

    lo, hi = abs(splitting), energy + abs(splitting)
    assert volume_ratio(lo) < 1 <= volume_ratio(hi)
    for _ in range(80):
        mid = (lo + hi) / 2
        if volume_ratio(mid) < 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def relaxation_poles(frozen_stiffness, relaxation, strength=1.0):
    # Inertia is 1 in this dimensionless comparison.
    roots = np.roots([relaxation, 1.0, relaxation * frozen_stiffness,
                      frozen_stiffness - strength])
    return sorted([(round(float(v.real), 10), round(float(v.imag), 10))
                   for v in roots])


def run():
    # Keep Gibbs inverse temperature b/e = 1 while changing bath size.
    bath_rows = []
    for b in (1, 2, 5, 50):
        e, h, g = float(b), 0.001, 1.0
        plus = adiabatic_energy_offset(b, e, g*h)
        minus = adiabatic_energy_offset(b, e, -g*h)
        numerical = (plus + minus - 2*e) / h**2
        predicted = -g**2 * (b-1) / e
        assert abs(numerical - predicted) < 1e-5
        bath_rows.append({"modes": b, "unperturbed_bath_energy": e,
                          "curvature": predicted, "finite_difference": round(numerical, 6)})

    beta, gap, slope = 1.3, 0.8, 0.7
    configurations = [(0, 0), (1, 0), (0, 1), (1, 1)]
    weights = np.array([math.exp(-beta * gap * (a+b)) for a, b in configurations])
    weights /= weights.sum()
    force = np.array([slope * (a-b) for a, b in configurations])
    total_curvature = -beta*(weights @ force**2 - (weights @ force)**2)
    p_one = float(sum(w for w, (a, b) in zip(weights, configurations) if a+b == 1))
    conditional_curvature = -beta*slope**2
    assert math.isclose(total_curvature, p_one*conditional_curvature, abs_tol=1e-14)

    frequency_rows = []
    for x in (0.1, 1.0, 10.0):
        coefficient = -1/(1-1j*x)
        frequency_rows.append({"omega_tau": x, "softening_fraction": -coefficient.real,
                               "loss_over_static_softening": -coefficient.imag})

    stable = relaxation_poles(1.2, 5.)
    unstable = relaxation_poles(.8, 5.)
    gamma = max(z[0] for z in unstable)
    assert max(z[0] for z in stable) < 0 < gamma
    assert abs((1+5*gamma)*(gamma**2+.8)-1) < 1e-8

    # Oxygen peak resolved for A (as received) in Table 1 of the UNESP paper.
    # Loss interpretation uses a weak-loss, isolated single relaxation.
    peak_q, tau = .00411, .03895
    return {
        "round": 3074, "unit_system": "dimensionless except the niobium example",
        "fixed_one_pair_finite_baths": bath_rows,
        "canonical_conditioning": {"beta": beta, "gap": gap, "slope": slope,
            "p_with_exactly_one_excitation": p_one, "fixed_one_curvature": conditional_curvature,
            "full_curvature": round(float(total_curvature), 12), "individually_frozen_curvature": 0},
        "dynamic_predictions": frequency_rows,
        "poles_at_relaxation_5": {"bare_stiffness_1p2": [list(z) for z in stable],
            "bare_stiffness_p8": [list(z) for z in unstable],
            "unstable_e_fold_time": round(1/gamma, 7)},
        "material_comparison": {"table": "https://repositorio.unesp.br/bitstreams/d87b47fe-40d1-42e4-a135-b86a8404bd88/download",
            "condition": "A, as received, oxygen in niobium", "peak_K": 438,
            "reported_time_s": tau, "reported_loss_peak_background_removed": peak_q,
            "reported_dilute_activation_eV": 1.15,
            "nominal_frequency_Hz_room_temperature": 4.0,
            "relaxation_frequency_Hz_from_table_time": round(1/(2*math.pi*tau), 8),
            "conditional_weak_loss_relative_stiffness_step": 2*peak_q,
            "Weller_mean_activation_eV": 1.15, "Weller_uncertainty_eV": .01,
            "Weller_DOI": "10.1002/pssb.2221720115",
            "measured_clock_array_material_response": False}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = run()
    output = Path(__file__).with_name("independent_results.json")
    if args.check:
        if computed != json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("3074 independent saved results differ")
        print("3074 closed-bath curvature and relaxation poles verified")
    else:
        output.write_text(json.dumps(computed, indent=2)+"\n", encoding="utf-8")
