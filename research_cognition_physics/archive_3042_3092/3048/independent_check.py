"""Two real terrestrial readout procedures and an isochemical H/D source-swap design."""
import argparse
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path


ROOT = Path(__file__).resolve().parent
getcontext().prec = 48


def gram(q, r, strength):
    return 1 + strength * q * r


def gas_gate(a, strength, mass_correction=D(0)):
    # Correction is in u per molecule; electronic binding is part of the physical payload.
    xh = (2 - 2*a) / (2*D("1.00782503223") - mass_correction)
    xd = (2 - 4*a) / (2*D("2.01410177812") - mass_correction)
    ghd = gram(xh, xd, strength)
    measured = gram(xh, xh, strength) * gram(xd, xd, strength) / ghd**2 - 1
    formula = strength * (xh - xd)**2 / ghd**2
    assert abs(measured - formula) < D("1e-46")
    return measured


def run():
    a = D(".49")
    xmin_per_A = D(".98")
    qmax = D(".55") / xmin_per_A  # .45<=a<=.55, 0<=Z/A<=1
    q_al_max = max(abs((13 - 27*aa) / D("26.98153853")) for aa in [D(".45"), D(".55")])
    q_al = (13 - 27*a) / D("26.98153853")
    q_be = (4 - 9*a) / D("9.012183065")
    al_be_diff = q_be - q_al
    upper_sun = D("5.2e-13") + 3 * D("4.0e-13")
    results = {}
    for strength in [D("0"), D("1e-5"), D("1e-11")]:
        # q_E=0; arbitrary mixtures of qualifying neutral materials, no liquid-ratio fit.
        old_max = strength * q_al_max / xmin_per_A / (1 - strength*q_al_max*qmax)
        assert old_max < D("3.2e-5")  # Inside measured one-width window for either sign.
        sol_min = strength * D(".1") * abs(al_be_diff) / (1 + strength*D(".55"))
        sol_max = strength * D(".55") * abs(al_be_diff) / (1 - strength*D(".55"))
        contrast = gas_gate(a, strength)
        # Allow independent 0..10 eV molecular mass deficits.  The input charges
        # for a=.49 are positive, so bound differences and denominators individually.
        dm = D(10)/D("931494102.42")
        qh0 = (2 - 2*a)/(2*D("1.00782503223"))
        qh1 = (2 - 2*a)/(2*D("1.00782503223") - dm)
        qd0 = (2 - 4*a)/(2*D("2.01410177812"))
        qd1 = (2 - 4*a)/(2*D("2.01410177812") - dm)
        contrast_lo = strength * (qh0 - qd1)**2 / gram(qh1, qd1, strength)**2
        contrast_hi = strength * (qh1 - qd0)**2 / gram(qh0, qd0, strength)**2
        assert contrast_lo <= contrast + D("1e-46") and contrast <= contrast_hi + D("1e-46")
        results[str(strength)] = {
            "reciprocal_lunar_internal_self_force_coefficient": 0,
            "old_float_matched_liquid_vs_PTFE_fraction_abs_upper": float(old_max),
            "solar_Be_Al_abs_eta_model_range": [float(sol_min), float(sol_max)],
            "H2_D2_logical_four_force_ratio_minus_one": float(contrast),
            "H2_D2_defect_bound_range": [float(contrast_lo), float(contrast_hi)],
            "solar_min_over_three_width_ceiling": float(sol_min/upper_sun),
        }
    # If strength>=0, .1 e / (1+.55*strength) times |dq| is a lower bound.
    max_strength = upper_sun / (D(".1")*abs(al_be_diff) - D(".55")*upper_sun)
    return {
        "lunar_scaled_worst_printed_limit": float(5*D("7.7e-15")),
        "old_Kreuzer_signed_interval_one_width": [-0.000032, 0.000056],
        "reference_earth_Z_over_A_example": float(a),
        "Be_minus_Al_extra_charge_per_u": float(al_be_diff),
        "solar_Be_Al_three_printed_width_abs_ceiling": float(upper_sun),
        "conditional_strength_upper_from_one_solar_pair": float(max_strength),
        "conditional_H2_D2_cross_ratio_cap_for_point_atomic_masses": float(gas_gate(a, max_strength)),
        "comparison": results,
    }


def equivalent(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-28)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    target = ROOT / "independent_results.json"
    actual = run()
    if args.write:
        target.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        assert equivalent(actual, json.loads(target.read_text(encoding="utf-8")))
        print("3048 independent: reciprocity, float matching and source switch verified")
