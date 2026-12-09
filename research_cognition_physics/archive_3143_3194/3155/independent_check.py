"""Refit two electroweak ports after a dimension-five boundary perturbation."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PI = math.pi
DIRECTION = (1, 3, -2)


def zero(f, lo, hi):
    assert f(lo)*f(hi) < 0
    for _ in range(80):
        mid = (lo + hi)/2
        if f(mid)*f(lo) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def run(c):
    m, ms = c["MZ_GeV"], c["fixed_main_soft_scale_GeV"]
    e1, e2 = [4*PI/c[k][0]**2 for k in ("g1_canonical_MSbar_six","g2_MSbar_six")]
    gn = c["G_N_GeV_minus_two"][0]
    top = c["top_matching_GeV"][0]
    measured, unc = c["alpha_strong_5_held"]
    length = math.exp((1-0.5772156649015329)/2)/(4*PI*3**0.75*math.sqrt(gn))
    x = math.log(ms/m)
    def port(t):
        def high(u):
            return length*math.sqrt(4*PI/u)
        def y(u):
            return math.log(high(u)/ms)
        u = zero(lambda z: z+t+(4.1*x+6.6*y(z))/(2*PI)-e1, 13., 60.)
        w = (e2-u-3*t-2/(12*PI))*(2*PI)+19*x/6-y(u)
        z = w/2
        inverse = u-2*t+(-7*x-3*y(u)+3*z)/(2*PI)+3/(12*PI)-math.log(top/m)/(3*PI)
        return u, high(u), high(u)*math.exp(-z), inverse
    baseline = port(0)
    fit = zero(lambda t: port(t)[-1]-1/measured, -.2,.2)
    low, high = [zero(lambda t: port(t)[-1]-1/v,-.2,.2) for v in (measured-unc,measured+unc)]
    u, scale, common, inverse = port(fit)
    derivative = -6-1.2/(2*PI)/(2*baseline[0]-6.6/(2*PI))
    numeric = (port(.0001)[-1]-port(-.0001)[-1])/.0002
    assert abs(derivative-numeric)<1e-8 and abs(inverse-1/measured)<1e-12
    multiplicity = (1,3,8)
    rates = [n*(d/(u+fit*d))**2 for n,d in zip(multiplicity,DIRECTION)]
    def compare_projection(vec):
        return sum(b*d for b,d in zip(vec,DIRECTION))
    assert compare_projection([5,-3,-2])==0 and compare_projection([.5,-1.5,1])==-6
    return {
        "baseline_alpha5":1/baseline[-1],"measured_alpha5_input_for_inverse_fit":measured,
        "refitted_inverse_strong_slope":derivative,"lambda_for_equal_masses":fit,
        "lambda_interval_strong_input_only":[low,high],
        "unified_inverse_alpha":u,"M_GeV":scale,"common_adjoint_mass_GeV":common,
        "kinetic_fractional_changes":[fit*v/u for v in DIRECTION],
        "radial_two_gauge_partial_width_ratios_to_Y": [v/rates[0] for v in rates],
        "held_example_lambda_0p03_alpha5":1/port(.03)[-1],
    }


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"independent_results.json"
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3155 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

