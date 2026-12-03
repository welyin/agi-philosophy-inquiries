"""Compare an emitter record with a charge-conjugate pair of finite-cell rates."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def charge_cell(initial, final):
    total = np.vdot(initial, initial).real + np.vdot(final, final).real
    plus = np.linalg.norm(initial + final) ** 2
    minus = np.linalg.norm(initial - final) ** 2
    asymmetry = (plus - minus) / (plus + minus)
    best_record = np.linalg.eigvalsh(
        (np.outer(initial, initial.conj()) - np.outer(final, final.conj())) / total
    )
    distinguishability = sum(abs(best_record))
    fsr_fraction = np.vdot(final, final).real / total
    fraction_floor = (1 - math.sqrt(max(0.0, 1 - asymmetry**2))) / 2
    assert fraction_floor <= fsr_fraction + 1e-12
    assert fraction_floor <= 1 - fsr_fraction + 1e-12
    assert distinguishability**2 + asymmetry**2 <= 1 + 1e-12
    return [round(float(x), 10) for x in (asymmetry, distinguishability, fsr_fraction, fraction_floor)]


def result():
    root_s, pair_mass = 10.58, 5.0
    # Eq. (6), sin(theta_gamma)=sin(theta)=cos(phi)=1, massless Born example.
    cell = charge_cell(np.array([root_s, 0.]), np.array([-pair_mass, 0.]))
    logged = charge_cell(np.array([root_s, 0.]), np.array([0., pair_mass]))
    assert math.isclose(cell[0], -2*root_s*pair_mass/(root_s**2 + pair_mass**2), abs_tol=1e-10)
    assert logged[:2] == [0, 1]
    generator = np.random.default_rng(1914)
    for _ in range(200):
        amplitudes = generator.normal(size=(4, 9))
        charge_cell(amplitudes[0]+1j*amplitudes[1], amplitudes[2]+1j*amplitudes[3])
    # An unmatched efficiency can manufacture an odd effect even for orthogonal histories.
    false_asymmetry = (0.9-0.7)/(0.9+0.7)
    muon_mass = 0.1056583755
    unit = 2*math.sqrt(2)*muon_mass/3
    required = math.ceil(root_s/unit)
    assert (required-1)*unit < root_s <= required*unit
    return {
        "order_for_rows": ["charge_asymmetry", "best_history_distinguishability",
                           "final_radiation_intensity_fraction", "lower_fraction_of_each_sector"],
        "central_cell_massless_born_model": cell,
        "orthogonal_history_records_same_even_rate": logged,
        "unmatched_efficiencies_false_asymmetry": round(false_asymmetry, 8),
        "conditional_scale_only": {"sqrt_s_over_mu_mass": round(root_s/muon_mass, 8),
                                   "original_three_excitations_in_GeV": round(3*unit, 9),
                                   "minimum_paid_excitations_to_reach_energy": required}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = result()
    wire = json.dumps(data, indent=2) + "\n"
    output = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert json.loads(output.read_text(encoding="utf8")) == data
    else:
        output.write_text(wire, encoding="utf8")
    print("1914 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
