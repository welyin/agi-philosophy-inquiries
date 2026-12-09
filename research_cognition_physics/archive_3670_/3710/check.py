"""Propagate independent absorption, lifetime and residual-spectrum inputs."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
C = P["A_rate_s_from_au"]*1e-9


def evaluate(pair, shift):
    value, spread = pair
    return value + shift*spread


def main_lines(atom, method, shift):
    # Each endpoint uses the same sign for all line lifetimes. No independence assumed.
    energy = [e-shift*P["energy_rounding_Eh"][atom] for e in P["energies_Eh_D1_D2"][atom]]
    if method == "Cs_absorption_pump":
        lifetime = evaluate(P["Cs_Patterson2015_D2_ns"], -shift)
        s2 = 4/(C*lifetime*energy[1]**3)
        ratio = evaluate(P["Cs_Rafac1998_D2_D1_line_strength_ratio"], -shift)
        strengths = [s2/ratio, s2]
    else:
        strengths = [g/(C*evaluate(t,-shift)*e**3)
                     for g,t,e in zip([2,4],P[method],energy)]
    return [s/(3*e) for s,e in zip(strengths,energy)]


def residual(atom, shift):
    if atom == "Cs":
        return evaluate(P["Cs_static_residual_au"], shift)
    data = P["K_residual_static_components"]
    # Fixed line energies; contribution is quadratic in the published reduced matrix element.
    tail_lines = [a*(evaluate(m,shift)/m[0])**2 for a,m in
                  zip(data["5p1_5p3_6p1_6p3_au"],data["matrix_elements_au"])]
    return sum(tail_lines) + sum(evaluate(data[name],shift) for name in
                                 ["other_valence_au","core_au","core_valence_au"])


def predict():
    old = json.loads((HERE.parent/"3708"/"inputs.json").read_text(encoding="utf8"))
    mass_ratio = old["Cs133_mass_u"]/old["K39_mass_u"]
    rows = []
    for ka in ["K_Wang1997_ns","K_Volz1996_ns"]:
        for cs in ["Cs_Rafac1999_ns","Cs_absorption_pump"]:
            k_lines, cs_lines = main_lines("K",ka,0), main_lines("Cs",cs,0)
            centers = [sum(k_lines) + residual("K",0), sum(cs_lines) + residual("Cs",0)]
            ratio = centers[1]/centers[0]
            boxes = []
            for mult in P["sensitivity_box_multipliers"]:
                def endpoints(s):
                    k = sum(main_lines("K",ka,-s))
                    c = sum(main_lines("Cs",cs,s))
                    return c/k, (c+residual("Cs",s))/(k+residual("K",-s))
                minus, plus = endpoints(-mult), endpoints(mult)
                boxes.append({"factor":mult,"D_only":[minus[0],plus[0]],
                              "with_residual":[minus[1],plus[1]]})
            rows.append({"K_method":ka,"Cs_method":cs,"D_contributions_K_Cs":[k_lines,cs_lines],
                         "alpha_K_Cs":centers,"D_only_ratio":sum(cs_lines)/sum(k_lines),
                         "ratio_Cs_K":ratio,"ratio_K_Cs":1/ratio,"windows":boxes,
                         "3708_mass_weighted_static_acceleration_ratio":mass_ratio/ratio})
    return {"residual_K_Cs_au":[residual("K",0),residual("Cs",0)],
            "K_residual_unit_sensitivity_box":[residual("K",-1),residual("K",1)],
            "rows":rows}


def compare_with_experiment(result):
    target = P["holdout_Cs_over_K"]
    published = target["2015_table_IV"]
    width = math.hypot(target["statistical_sem"],target["systematic"])
    for r in result["rows"]:
        k, c = map(sum,r["D_contributions_K_Cs"])
        r["residual_combination_required_by_holdout_au"] = published*k-c
        r["residual_combination_from_independent_central_inputs_au"] = (
            residual("Cs",0)-published*residual("K",0))
        for box in r["windows"]:
            for name in ["D_only","with_residual"]:
                low, high = box[name]
                box[name+"_gap_to_experimental_one_error"] = max(
                    0.0, low-(published+width), (published-width)-high)
    result["published_ratio_and_combined_standard_uncertainty"] = [published,width]
    return result


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            compare(x[k], y[k])
    elif isinstance(x,list):
        assert len(x) == len(y)
        for a,b in zip(x,y):
            compare(a,b)
    elif isinstance(x,str):
        assert x == y
    else:
        assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    predictions = predict()
    # Test the separation of the published ratio from every forward prediction.
    held = P.pop("holdout_Cs_over_K")
    compare(predict(), predictions)
    P["holdout_Cs_over_K"] = held
    out = compare_with_experiment(predictions)
    if args.check:
        compare(out,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3710 independent spectral predictions and four published-ratio comparisons verified")
    else:
        print(json.dumps(out,indent=2))
