"""Exact Jaynes-Cummings control and decimal transfer of the archived rare tag."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"),parse_float=Decimal)


def diagnostic():
    alpha, gt, nmax = .36, .08, 26
    mu = alpha**2
    probabilities = [math.exp(-mu)]
    for n in range(1,nmax+1):
        probabilities.append(probabilities[-1]*mu/n)
    upper_tail = probabilities[-1]*mu/(nmax+1)/(1-mu/(nmax+2))
    assert upper_tail < 1e-48
    clicked = [p * math.sin(gt*math.sqrt(n))**2 for n,p in enumerate(probabilities)]
    ptr = math.fsum(clicked)
    contrast = math.fsum((-1)**n*q for n,q in enumerate(clicked))/ptr
    baseline = math.exp(-2*mu)
    assert contrast < 0 < baseline and math.isclose(math.fsum(probabilities),1.)
    return {"alpha":alpha,"gt":gt,"tag_probability_both":ptr,
            "unselected_X_both":baseline,"conditional_X_entangled_write":contrast,
            "conditional_X_product_marginals":baseline,"poisson_tail_upper":upper_tail,
            "conditional_X_truncation_upper":2*upper_tail/ptr,
            "failed_inverse_vacuum_product":-math.expm1(-4*mu)/2,
            "inverse_mean_product":2*mu}


def material():
    d=read("inputs.json")
    source, archived, gate = (read(d[key]) for key in ("source","tag","gate"))
    material_rows={}
    alpha=source["source_mean_number_upper"].sqrt()
    for key,cal in archived["models"].items():
        amp=cal["leading_inclusive_tag_probability"].sqrt()
        cubic=cal["cubic_amplitude_remainder"]
        k=source["models"][key]["all_momentum_Ksup2_upper"].sqrt()
        dressed=gate["late_T"]*k*(1+alpha)+amp
        mc=gate["amplitude_relative_numerical_margin"]
        signed={}
        for name,extra in [("vacuum",(1+amp)*d["vacuum_defect_only"].sqrt()),
                           ("mean",dressed*d["residual_mean_alternative"].sqrt())]:
            radius=cubic+extra
            smallest=amp*(1-mc)-radius
            success=smallest**2
            norm_bound=4*radius/smallest
            v=gate["tag_relative_efficiency_variation"]
            bias=2*v/(1-v)+2*gate["false_tag_probability_per_start_upper"]/(
                success*gate["nominal_efficiency"]*(1-v))
            score=-archived["unselected_YY_free"]-norm_bound-bias-gate["registered_field_score_error"]
            score-=gate["conditional_sign_read_error"]+gate["statistical_halfwidth"]
            assert score>Decimal(".00255")
            signed[name]={"tag_lower":float(success),"signed_lower":float(score)}
        material_rows[key]=signed
    efficiency=d["monitor_efficiency_lower"]
    lnalpha=d["confidence_failure"].ln()
    def samples(p):
        return float(lnalpha / (1-efficiency*p).ln())
    return {"rows":material_rows,"zero_click_exact_threshold":samples(d["vacuum_defect_only"]),
            "bounded_stock_zero_click_exact_threshold":samples(d["residual_mean_alternative"]/d["monitor_stock_cap"])}


def compare(actual, expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for k in actual:
            compare(actual[k],expected[k])
    else:
        assert math.isclose(actual,float(expected),abs_tol=0,rel_tol=3e-13),(actual,expected)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    with localcontext() as ctx:
        ctx.prec=95
        result={"single_mode_control":diagnostic(),"archived_full_source":material()}
    if parser.parse_args().check:
        compare(result,read("independent_results.json"))
        print("2903 exact single mode, public marginal countermodel, old source budgets passed")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
