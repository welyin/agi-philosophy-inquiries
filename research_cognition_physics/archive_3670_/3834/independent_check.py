"""Recompute the composite-reference nuisance using independent optical clocks."""
import argparse
import json
from pathlib import Path
from decimal import Decimal as D, localcontext
from itertools import product

HERE = Path(__file__).resolve().parent


def calculate(data):
    r, clock, solar = (data[name] for name in ("reference", "clocks", "solar"))
    t = D(1) + r["two_electrons"] - r["hydrogen_binding"] - r["affinity"] + r["dynamic_field_term"]
    assert abs(t - r["published_T"]) < D("3e-14")
    b = r["hydrogen_binding"] + r["affinity"]
    w_binding = b / t
    w_mu = (r["two_electrons"] - b) / t
    w_alpha = 2 * w_binding
    limits = [[v - ds, v + ds] for v, ds in (clock["K_mp_me"], clock["K_alpha"])]
    extremes = [-w_mu * k_mu - w_alpha * k_alpha for k_mu, k_alpha in product(*limits)]
    f = solar["factor"]
    slope = f * solar["illustrative_delta_alpha_g"]
    ordinary = max(map(abs, extremes))
    swing = 2 * solar["half_swing"]
    full_cost = []
    for u in (-swing/2, D(0), swing/2):
        residual_affinity = t * (1 - (-slope*u).exp())
        t_new = t - residual_affinity
        assert r["affinity"] + residual_affinity > 0
        assert abs(t_new * (slope*u).exp() / t - 1) < D("1e-42")
        full_cost.append(residual_affinity * r["m_p_c2_eV"])
    delta_e = full_cost[-1] - full_cost[0]
    assert ordinary < D("5.67e-10") and D("0.027") < delta_e < D("0.029")
    assert slope/w_mu > 80 and ordinary*swing < D("1.88e-19")

    def clean(x):
        return float(f"{x:.12g}")

    return {k: clean(v) for k, v in {
        "effective_mass_ratio": t, "mass_ratio_slope_weight": w_mu,
        "fine_structure_slope_weight": w_alpha, "field_weight": r["dynamic_field_term"]/t,
        "max_abs_reference_slope_at_box_corners": ordinary,
        "annual_max_reference_fractional_excursion": ordinary*swing,
        "equivalent_max_abs_delta_alpha_g": ordinary/f,
        "required_mu_slope_to_cancel_illustrative_slope": slope/w_mu,
        "required_extra_fractional_total_binding_slope_at_midpoint": slope/w_binding,
        "exact_alternative_full_peak_to_peak_affinity_change_eV": delta_e,
        "covered_change_eV_to_first_order": delta_e*solar["coverage_fraction"]}.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"), parse_float=D, parse_int=D)
    with localcontext() as ctx:
        ctx.prec = 52
        results = calculate(data)
    target = HERE/"independent_results.json"
    if args.check:
        assert results == json.loads(target.read_text(encoding="utf8"))
    else:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(results, indent=2) + "\n")
    print("Composite reference and seasonal optical-clock checks passed")


if __name__ == "__main__":
    main()
