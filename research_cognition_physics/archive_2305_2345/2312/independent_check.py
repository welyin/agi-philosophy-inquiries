"""Lift the 3/8 receiver path to measured recoil, matter and finite receiver accounts."""
import argparse
from fractions import Fraction
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def historical_contact():
    source = STAGE / "../archive_2198_2240/2231/check.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == "b4df8b39f8f116eb81725ce40b490a4ae9bf9704e4c3c54aa2da278124612a38"
    spec = spec_from_file_location("round2231", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fraction_string(value):
    return str(Fraction(value))


def audit():
    source = historical_contact()
    matter = source.THERM["matter_levels"]
    gap = source.GAP
    emission = matter["B_parent"] - matter["B_daughter"]
    assert (gap, emission, source.TOP, source.ACTIVE) == (3, 8, 32, 30)
    assert source.THERM["routes"]["1"][-1] == "emit_at_B"
    # Positive branch of the old calibrated contact; the reciprocal acts by its adjoint.
    jump = dict(((j, h), coefficient) for j, h, coefficient in source.contact(2, 0, 0))
    assert abs(abs(jump[1, gap])**2 - 3 / 4) < 1e-12
    for h in range(source.TOP + 1):
        destinations = {(j, v) for j, v, _ in source.contact(2, h, 0)}
        assert ((1, h + gap) in destinations) == (h < source.ACTIVE and h % 6 < 3)
    bound = gap + emission - 1
    q = source.RATIO
    daughter_odds = Fraction(1, 2)
    donation_ratio = q**gap
    release_ratio = q**emission * daughter_odds

    frozen_work = 2
    path = [0]
    # Eight separate counterrotor pairs and three named pieces supplied at B.
    ready_rotors, remaining_daughters = emission, gap
    probability = Fraction(1)
    total_ratio = Fraction(1)
    source_energy = lambda hot, daughters: (
        hot * 4 + (emission - hot) + daughters * matter["B_daughter"]
        + (gap - daughters) * matter["B_parent"])
    energy_initial = source_energy(ready_rotors, remaining_daughters)
    for _ in range(bound + 1):
        k = path[-1]
        if k + gap <= bound:
            # H=0 at the contact. Number-resolve its jump before acting on R,H.
            assert ready_rotors
            ready_rotors -= 1
            next_k = k + gap
            # Balanced two-mode mixer takes |k,3> to |k+3,0> on this recorded arm.
            probability *= Fraction(3, 4) * Fraction(comb(next_k, gap), 2**next_k)
            total_ratio *= donation_ratio
        else:
            assert remaining_daughters and k >= emission
            remaining_daughters -= 1
            next_k = k - emission
            total_ratio /= release_ratio
        assert frozen_work + max(k, next_k) <= min(source.TOP, source.THERM["work_top"])
        assert next_k + source_energy(ready_rotors, remaining_daughters) == energy_initial
        path.append(next_k)

    assert path[-1] == path[0] and len(set(path[:-1])) == 11
    assert (ready_rotors, remaining_daughters) == (0, 0)
    assert energy_initial == 53 and total_ratio == daughter_odds**-3 == 8
    p_zero = 1 / sum(q**n for n in range(source.TOP + 1))
    # Specified product preparation with equiprobable rotor levels; logistics not included.
    p_initial = p_zero**2 * Fraction(1, 2)**8 * (daughter_odds / (1 + daughter_odds))**3
    p_reverse = p_zero**2 * Fraction(1, 2)**8 * (1 / (1 + daughter_odds))**3
    assert p_reverse / p_initial == total_ratio
    # For two equal, individually nondegenerate ladders the complete receiver shell has k+1 terms.
    shell_mass = [(k + 1) * q**k for k in range(bound + 1)]
    assert all(shell_mass[k + gap] / shell_mass[k] == donation_ratio * Fraction(k + 4, k + 1)
               for k in range(bound - gap + 1))
    assert all(shell_mass[k + emission] / shell_mass[k] ==
               (release_ratio / daughter_odds) * Fraction(k + 9, k + 1)
               for k in range(bound - emission + 1))
    return {
        "receiver_path_with_real_recorded_intermediate_splits": path,
        "kinetic_energy_initial_final": [8 * 4, 8],
        "material_energy_initial_final": [3 * matter["B_daughter"], 3 * matter["B_parent"]],
        "accounted_energy_including_fixed_W": energy_initial + frozen_work,
        "receiver_pair_gibbs_factor_per_cell": str(q),
        "named_matter_daughter_to_parent_preparation_odds": str(daughter_odds),
        "up3_and_up8_full_microstate_preparation_ratios": [str(donation_ratio), str(release_ratio)],
        "reverse_to_forward_full_path_preparation_ratio": str(total_ratio),
        "receiver_only_cycle_product_after_calibrating_donors": "1",
        "success_conditional_on_exact_initial_accounts_and_additional_controls": str(probability),
        "success_conditional_decimal": float(f"{float(probability):.12g}"),
        "forward_per_assumed_product_preparation": float(f"{float(probability*p_initial):.12g}"),
        "reverse_per_assumed_product_preparation": float(f"{float(probability*p_reverse):.12g}"),
        "raw_receiver_shell_up3_ratios_K0_K1": [fraction_string(shell_mass[k + gap] / shell_mass[k])
                                               for k in (0, 1)],
        "source_delivery_and_record_reset_certified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    result = (json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    target = HERE / "independent_results.json"
    if options.check:
        if target.read_bytes() != result:
            raise SystemExit("round 2312 independent result differs")
    else:
        with target.open("xb") as output:
            output.write(result)
    print("2312 independent", hashlib.sha256(result).hexdigest()[:12])
