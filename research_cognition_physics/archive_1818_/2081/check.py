"""Reconstruct the HD+ binding test from measured masses, thresholds and ratios."""
import argparse
import hashlib
import json
from decimal import Decimal as D
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
ONE = D(1)


def marginal_box(rows, value, widths=2):
    endpoints = [(x - widths * u, x + widths * u) for x, u in rows]
    values = [value(*point) for point in product(*endpoints)]
    return [min(values), max(values)]


def numbers(data):
    return {name: tuple(map(D, row)) for name, row in data.items()}


def calculate():
    data = json.loads((HERE / "inputs.json").read_bytes())
    units = data["units"]
    uc, uc_err = map(D, units["u_c2_eV"])
    hc = D(100) * D(units["h_J_s"]) * D(units["c_m_s"]) / D(units["elementary_charge_C"])
    mass = numbers(data["masses_u"])
    masses = [mass[k] for k in ("p", "d", "e", "hdplus")]
    w = data["spectroscopy_cm_inverse"]
    lines = [tuple(map(D, w[k])) for k in ("atomic_H", "atomic_D", "neutral_dissociation_2004", "neutral_ionization_2023")]
    def signed(a, b, c, d):
        return a + b + c - d
    def mass_defect(a, b, c, d, scale):
        return signed(a, b, c, d) * scale
    delta_mass = signed(*(x for x, u in masses))
    defect = delta_mass * uc
    optical_cm = signed(*(x for x, u in lines))
    optical = hc * optical_cm
    optic_box = marginal_box(lines, lambda *x: hc * signed(*x))
    mass_box = marginal_box(masses + [(uc, uc_err)], mass_defect)
    atom, atom_u = lines[1]
    atomic = hc * atom
    molecular = optical - atomic
    # Conditional molecular coefficient: eliminate I(D) algebraically in B_spec-I(D).
    k_rows = masses + [(uc, uc_err)] + lines
    def mol_slope(p, d, e, hd, scale, h_ip, d_ip, neutral_d0, neutral_ip):
        return (mass_defect(p, d, e, hd, scale)-hc*d_ip) / (hc*(h_ip + neutral_d0-neutral_ip))
    k_box = marginal_box(k_rows, mol_slope)
    ratios = numbers(data["positive_frequency_ratios"])
    order = ("c6_over_p", "c6_over_d", "c6_over_e", "c4_over_hdplus", "p_over_c4")
    r_rows = [ratios[k] for k in order]
    rp, rd, re, rf, s = [r[0] for r in r_rows]
    def ratio_closure(p, d, e, f, bridge):
        return ONE + (d + e)/p - f * bridge
    dimensionless = ratio_closure(rp, rd, re, rf, s)
    free_box = marginal_box(r_rows, ratio_closure)
    low, high = [D(s)*10**6 for s in units["proton_scale_MeV_bracket"]]
    scale = D(units["proton_scale_MeV_for_display"])*10**6
    free_eV = [free_box[0]*low, free_box[1]*high]
    bridge_box = marginal_box(r_rows[:4], lambda p,d,e,f: (ONE+(d+e)/p)/f)
    bridge_prediction = [(bridge_box[0] - optic_box[1]/(low*(rf-2*r_rows[3][1]))),
                         (bridge_box[1] - optic_box[0]/(high*(rf+2*r_rows[3][1])))]
    free_k = [(free_eV[0]-hc*(atom+2*atom_u))/(optic_box[1]-hc*(atom-2*atom_u)),
              (free_eV[1]-hc*(atom-2*atom_u))/(optic_box[0]-hc*(atom+2*atom_u))]
    ionizations = list(map(D, data["carbon_ionizations_eV"]))
    a = (rp+rd)/6
    b = rf/4
    carbon_sensitivity = a * sum(ionizations) - b*sum(ionizations[:4])
    bridge_opt = (ONE+(rd+re)/rp-optical/scale)/rf
    assert abs((bridge_opt-s)*rf*scale-(dimensionless*scale-optical)) < D("1e-15")
    assert mass_box[0] < optical < mass_box[1]
    assert free_eV[0] > atomic and free_eV[0] < optical < free_eV[1]
    assert 0 < k_box[0] < 1 < k_box[1] and 0 < free_k[0] < 1 < free_k[1]
    assert 220 < carbon_sensitivity < 224
    assert max(bridge_prediction[0], s-2*r_rows[-1][1]) < min(bridge_prediction[1], s+2*r_rows[-1][1])
    def out(x):
        if isinstance(x, list):
            return [out(i) for i in x]
        return format(x, ".13g")
    result = {
        "hc_eV_per_cm_inverse": hc, "mass_defect_u": delta_mass, "mass_defect_eV": defect,
        "mass_defect_two_width_box_eV": mass_box, "independent_quadrature_for_comparison_eV": uc*sum(u*u for x,u in masses).sqrt(),
        "optical_total_cm_inverse": optical_cm, "optical_total_eV": optical, "optical_two_width_box_eV": optic_box,
        "atomic_D_eV": atomic, "molecular_D_plus_proton_threshold_eV": molecular,
        "published_direct_minus_optical_eV": defect-optical, "predicted_HD_mass_u": sum(x for x,u in masses[:3])-optical/uc,
        "old_optical_total_eV_check_only": hc*(atom+D(w["molecular_dissociation_2004_check_only"][0])),
        "circular_theory_substitution_difference_cm_inverse": optical_cm-D(w["calculated_total_hdplus_not_used"]),
        "standard_reference_molecular_inertia_coefficient_central": (defect-atomic)/molecular,
        "standard_reference_molecular_inertia_coefficient_two_width_box": k_box,
        "fully_ratio_based_defect_over_mp": dimensionless, "fully_ratio_based_two_width_box_over_mp": free_box,
        "fully_ratio_based_defect_eV": dimensionless*scale,"fully_ratio_based_two_width_envelope_eV": free_eV,
        "fully_ratio_based_molecular_coefficient_two_width_envelope": free_k,
        "held_out_Washington_bridge_observed": s,"held_out_bridge_prediction": bridge_opt,
        "held_out_bridge_prediction_two_width_envelope": bridge_prediction,
        "bridge_observed_two_width_box": [s-2*r_rows[-1][1],s+2*r_rows[-1][1]],
        "conventional_carbon_binding_sensitivity_eV": carbon_sensitivity,
        "carbon_fractional_shift_per_unit_HD_binding_fraction": optical/carbon_sensitivity,
    }
    return {k:out(v) for k,v in result.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = calculate()
    path = HERE / "results.json"
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise SystemExit("registered result differs")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
