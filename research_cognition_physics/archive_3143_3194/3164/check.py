"""Check discrete flat characters, vacuum counting, and two independent thermal readouts."""
import argparse
import cmath
import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def gas_pressure(dof_boson, dof_fermion):
    """Dimensionless pressure from the thermal logarithms, independent of the 7/8 rule."""
    def integrand(x):
        if x == 0:
            return 0.0
        q = math.exp(-x)
        return x*x * (-dof_boson*math.log1p(-q) + dof_fermion*math.log1p(q))

    n = 10000
    dx = 52.0 / n
    odd = math.fsum(integrand(j*dx) for j in range(1, n, 2))
    even = math.fsum(integrand(j*dx) for j in range(2, n, 2))
    return (integrand(52.0) + 4*odd + 2*even) * dx / (6*math.pi**2)


def adjoint_trace(charges, order, winding):
    phases = [cmath.exp(2j*math.pi*(winding*q % order)/order) for q in charges]
    return abs(sum(phases))**2 - 1


def solve(config):
    model = json.loads((HERE/config["compactification_inputs"]).read_bytes())
    spectrum = json.loads((HERE/config["light_spectrum"]).read_bytes())["all_wilson_choices"]
    order = model["order"]
    rows = {}
    for k in range(1, order):
        charges = [k*q for q in model["wilson_diag_exponents"]]
        assert sum(charges) == 0
        c2 = sum(q*r for q, r in combinations(charges, 2))
        assert c2 == -15*k*k
        # The lens-space choice of orientation here uses +sum(q^2)/(2p).
        lens_cs = Fraction(sum(q*q for q in charges), 2*order) % 1
        assert lens_cs == Fraction(-c2, order) % 1
        trace_one = adjoint_trace(charges, order, 1)
        trace_two = adjoint_trace(charges, order, 2)
        assert abs(trace_two - (trace_one-12)**2/6) < 1e-11
        pairs = spectrum[str(k)]["extra_pairs"]
        extras = 2*sum(config["paired_representations_dimensions"][r]*n for r,n in pairs.items())
        total = (model["net_families"] * config["chiral_dimensions_per_family"]
                 + config["visible_vector_dimension"] + extras)
        rows[str(k)] = {
            "holonomy_order": math.lcm(*(order//math.gcd(order,q) for q in charges)),
            "c2_coefficient_mod12": c2 % order, "lens_CS_plus_orientation_mod1": str(lens_cs),
            "adjoint_trace_one_turn": round(trace_one, 9),
            "adjoint_trace_two_turns": round(trace_two, 9),
            "extra_chiral_components": extras, "visible_light_vector_plus_chiral_dimensions": total,
            "thermal_visible_gstar": str(Fraction(15,4)*total)
        }
    a, b = [rows[str(k)] for k in config["main_pair"]]
    assert [a["c2_coefficient_mod12"], b["c2_coefficient_mod12"]] == [0,0]
    assert [a["holonomy_order"], b["holonomy_order"]] == [3, 2]
    assert [a["adjoint_trace_one_turn"], b["adjoint_trace_one_turn"]] == [6, 0]
    delta = b["extra_chiral_components"] - a["extra_chiral_components"]
    assert delta == 2
    dp = delta*math.pi**2/24
    thermal_integral = gas_pressure(2*delta, 2*delta)
    assert abs(dp - thermal_integral) < 1e-8
    extra = config["spectator_thermal_degrees_for_example"]
    entropy_ratio = ((Fraction(b["thermal_visible_gstar"])+extra)
                     / (Fraction(a["thermal_visible_gstar"])+extra))**0.25
    certified = [int(k) for k,row in rows.items() if row["c2_coefficient_mod12"] == 0]
    max_count = max(rows[str(k)]["extra_chiral_components"] for k in certified)
    return {
        "branches": rows, "universal_flat_c2_zero_for_nonidentity_k": certified,
        "gas_favored_among_universal_c2_zero_and_nonidentity":
            [k for k in certified if rows[str(k)]["extra_chiral_components"] == max_count],
        "thermal_difference_k6_minus_k4": {
            "delta_gstar": str(Fraction(15*delta,4)),
            "delta_f_over_T4": round(-dp, 9), "delta_p_over_T4_quadrature": round(thermal_integral,8),
            "delta_s_over_T3": round(4*dp, 9), "delta_u_over_T4": round(3*dp, 9),
            "entropy_ratio_at_fixed_energy_visible_only": round(entropy_ratio, 9)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve(json.loads((HERE/"inputs.json").read_bytes()))
    target = HERE/"results.json"
    if args.check:
        assert result == json.loads(target.read_bytes())
        print("3164 OK: integral c2, fractional CS, double winding, independent gas integral, fixed-energy ranking")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
