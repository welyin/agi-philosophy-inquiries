"""Thin-layer Stark and local-charge return tests. Run with -B [--check]."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def charges(hole, electron):
    return tuple(int(hole == j) - int(electron == j) for j in (1, 0, -1))


def solve(delta_nm, spacing_nm):
    weight = max(F(0), delta_nm / spacing_nm - 1)
    if weight > 1:
        raise ValueError("Slope exceeds all three-layer one-pair states")
    plus = { (1, -1): weight, (0, -1): 1 - weight }
    minus = { (-1, 1): weight, (-1, 0): 1 - weight }
    response = []
    for sign, branch in ((1, plus), (-1, minus)):
        dipole = sum((i - j) * p for (i, j), p in branch.items())
        assert spacing_nm * dipole == sign * delta_nm
        top = {s: sum(p for (i, j), p in branch.items()
                      if charges(i, j)[0] == s) for s in (-1, 0, 1)}
        response.append(top)
    mean = {s: (response[0][s] + response[1][s]) / 2 for s in (-1, 0, 1)}
    modulus_squared = mean[0] ** 2 + (mean[1] - mean[-1]) ** 2
    assert modulus_squared == (1 - weight) ** 2
    return {"simultaneous_outer_weight_min": float(weight),
            "balanced_local_pi_over_2_return_max": float(modulus_squared),
            "saturating_balanced_top_charge_minus_zero_plus":
                [float(mean[s]) for s in (-1, 0, 1)]}


def calculate():
    layer_states = list(product((1, 0, -1), repeat=2))
    for i, j in layer_states:
        top, middle, bottom = charges(i, j)
        assert top + middle + bottom == 0
        assert top - bottom == i - j
        for sign in (-1, 1):
            indicator = int(i == sign and j == -sign)
            assert indicator >= sign * (i - j) - 1
    h = F(1296, 2000)
    d = F(126, 100)
    partners = []
    for overlap in (0, 0.5, 1):
        # Bell output on |00>, |11>; flag overlap sets its sole coherence.
        density = ((.5, .5 * overlap), (.5 * overlap, .5))
        fidelity = sum(sum(row) for row in density) / 2
        assert fidelity == (1 + overlap) / 2
        partners.append([overlap, fidelity])
    return {
        "basis_states_checked": len(layer_states),
        "independent_bulk_spacing_nm": float(h),
        "effective_stark_separation_nominal_nm": float(d),
        "nominal_conditional": solve(d, h),
        "illustration_d_min_1p20_h_max_p66": solve(F(120, 100), F(66, 100)),
        "minimum_nominal_additional_dipole_nm_for_midplane_electron": float(d - h),
        "at_0p01_V_per_nm_nominal_energy_discrepancy_meV": float(10 * (d - h)),
        "required_outer_weight_for_strict_return_below_half":
            round(1 - 1 / math.sqrt(2), 12),
        "flag_overlap_and_best_phase_corrected_Bell_return": partners,
        "top_plus_bottom_charge_in_e_for_outer_pair_vs_central_electron": [0, 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    results = calculate()
    body = json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != results:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1968 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
