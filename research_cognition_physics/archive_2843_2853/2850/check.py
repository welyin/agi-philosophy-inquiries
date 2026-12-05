"""Colour recoupling on an electric link, with no prescribed colour-exchange vertex."""
import argparse
import cmath
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sector_amplitudes(ratio):
    """Symmetric return minus identity and outgoing amplitude at g*T=pi.

    Evaluate the detuned phase around the near-unity amplitude; range-reduce
    the registered decimal energy exactly before converting to binary64.
    """
    if ratio == 0:
        return complex(-2), 0j
    r = float(ratio)
    omega = math.hypot(r, 1)
    slow = math.pi / (omega+r)
    fast = cmath.exp(-2j * math.pi * float(ratio % 1) - 1j*slow)
    slow_exp = cmath.exp(1j * slow)
    slow_minus_one = complex(-2*math.sin(slow/2)**2, math.sin(slow))
    difference = slow_minus_one + (fast-slow_exp)/(2*omega*(omega+r))
    outward = (fast-slow_exp)/(2*omega)
    return difference, outward


def inspect(ratio):
    delta, outward = sector_amplitudes(ratio)
    assert abs(2*delta.real + abs(delta)**2 + abs(outward)**2) < 2.e-14
    normalization = 2 + abs(delta)
    failure = 4*(abs(delta)-delta.real)/normalization**2
    success = abs(2 + delta)**2/normalization**2
    assert abs(success + failure - 1) < 2.e-14
    return {
        "symmetric_return_minus_one": [delta.real, delta.imag],
        "symmetric_wrong_position_probability": abs(outward)**2,
        "antisymmetric_return": -1,
        "uncorrected_column_deviation": math.hypot(abs(delta), abs(outward)),
        "exact_logical_swap_probability": success,
        "logical_herald_failure_probability": failure,
    }


def four_colour_receipt():
    # Physical slots ordered as u,d,anti-u,anti-d. The colour transposition
    # acts on the first two indices while leaving their charge sites in place.
    identity = np.eye(3)
    direct = np.einsum("ac,bd->abcd", identity, identity) / 3
    crossed = direct.swapaxes(0, 1)
    gram = np.array([[np.vdot(x,y) for y in (direct,crossed)] for x in (direct,crossed)])
    original_read = abs(np.vdot(direct,crossed))**2
    assert np.allclose(gram, [[1,1/3],[1/3,1]])
    return {
        "both_flavour_matched_singlet_tests_after": original_read,
        "matching_span_gram_eigenvalues": np.linalg.eigvalsh(gram).tolist(),
        "single_quark_spectrum_before_and_after": [1/3]*3,
    }


def calculate():
    spec = json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    flux = Fraction(spec["fundamental_flux_energy_GeV"])
    kappa = flux / Fraction(4,3)
    hopping = Fraction(spec["single_particle_hop_GeV"])
    star = json.loads((ROOT/spec["previous_star"]).read_text(encoding="utf8"))
    assert Fraction(str(star["electric_scale_per_Casimir_per_link_GeV"])) == kappa
    assert Fraction(str(star["parallel_color_covariant_shuttle_GeV"])) == hopping
    r = kappa / hopping
    width = spec["electric_energy_example_GeV_per_integer_squared"]
    first, second = spec["flavour_charges"]
    bias_first = -float(flux) - width*first**2
    bias_second = -width*((first+second)**2-first**2)
    sample = inspect(r)
    zero = inspect(Fraction(0))
    assert zero["exact_logical_swap_probability"] < 1.e-29
    assert sample["logical_herald_failure_probability"] < 1.06e-14
    # Time over the whole schedule is 2*pi/g; switches are separate resources.
    duration = 2*math.pi*spec["hbar_GeV_s"]/float(hopping)
    # Integral of unaccounted Hamiltonian norm in the 3 driven legs.
    epsilon_schedule = 2*math.pi*(spec["pulse_area_error_example"]
                                 + spec["resonance_error_over_hop_example"])
    return {
        "single_flux_and_double_flux_energy_GeV": [float(flux), float(kappa*Fraction(4,3)), float(kappa*Fraction(10,3))],
        "example_site_biases_GeV": [bias_first,bias_second],
        "electric_energy_carried_at_full_fusion_example_GeV":
            [float(flux)+width*(first+second)**2, float(kappa*Fraction(10,3))+width*(first+second)**2],
        "switch_work_total_variation_bound_GeV": 2*(abs(bias_first)+abs(bias_second))+6*float(hopping),
        "three_pulses_proper_duration_s": duration,
        "sample": sample,
        "four_colour_receipt": four_colour_receipt(),
        "registered_conservative_undressed_schedule_error": epsilon_schedule,
        "other_ratios": {x:inspect(Fraction(x)) for x in spec["stress_kappa_over_hop"]},
    }


def compatible(left, right):
    if isinstance(left, dict):
        return left.keys()==right.keys() and all(compatible(v,right[k]) for k,v in left.items())
    if isinstance(left, list):
        return len(left)==len(right) and all(compatible(x,y) for x,y in zip(left,right))
    return math.isclose(left,right,rel_tol=2.e-12,abs_tol=1.e-58)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    file = ROOT/"results.json"
    if args.check:
        assert compatible(result,json.loads(file.read_text(encoding="utf8")))
        print("Verified the conditional electric-link recoupling and the four-slot receipt.")
    else:
        file.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
