"""Compare protected toroidal vector zero modes to finite-scale energy-shape data."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent


def normalized_comparison(row, left, right, coordinate):
    q, obs, stat, syst = row
    weight = (coordinate(q)-coordinate(left[0]))/(coordinate(right[0])-coordinate(left[0]))
    predicted = (1-weight)*left[1]+weight*right[1]
    # Distinct statistical samples. Unknown correlated systematics: use the
    # triangle bound on standard deviations for the linear combination.
    stat_var = stat**2+(1-weight)**2*left[2]**2+weight**2*right[2]**2
    sigma_bound = math.sqrt(stat_var+(syst+abs(1-weight)*left[3]+abs(weight)*right[3])**2)
    return {"value":predicted,"residual":obs-predicted,"upper_sd":sigma_bound}


def run(c):
    sp = c["spectrum"]
    ca = sp["adjoint_C_A"]
    parts = [Fraction(11,3)*ca,-Fraction(2,3)*ca*sp["adjoint_Weyl"],
             -Fraction(1,6)*ca*sp["adjoint_real_scalars"]]
    assert sum(parts) == 0
    bq = Fraction(11,3)*ca-Fraction(2,3)*sp["comparison_QCD_Dirac_fundamentals"]
    rows = c["l3"]["rows"]
    left,right = rows[0],rows[-1]
    assert [left[0],right[0]] == c["l3"]["calibration_GeV"]
    delta = left[1]-right[1]
    delta_sd = math.sqrt(left[2]**2+right[2]**2+(left[3]+right[3])**2)
    coefficient = delta/(1/left[0]-1/right[0])
    q2_scale = math.sqrt((right[0]**2-left[0]**2)/delta)
    holds = {}
    for row in rows[1:-1]:
        holds[str(row[0])] = {key:normalized_comparison(row,left,right,coord)
                              for key,coord in (("constant_plus_inverse_Q",lambda x:1/x),
                                                ("constant_plus_Q_squared",lambda x:x*x))}
    assert str(c["l3"]["highlighted_holdout_GeV"]) in holds
    base = c["alpha"]["u0"]
    lattice = {}
    for n,u,err in c["alpha"]["steps"]:
        log_scale = n*math.log(2)
        beff = 8*math.pi**2*(1/u-1/base)/log_scale
        lattice[str(n)] = {"scale_ratio":2**n,"fixed_coupling_residual":u-base,
                           "QCD_nf3_one_loop":1/(1/base+9*log_scale/(8*math.pi**2)),
                           "average_inverse_coupling_slope_beta0_units":beff,
                           "slope_error_linear":8*math.pi**2*err/(log_scale*u**2)}
    return {"one_loop_group_terms":list(map(float,parts)),"b0_fixed":float(sum(parts)),
            "b0_five_flavor_QCD":float(bq),"particle_level_endpoints":{
            "fall":delta,"upper_sd":delta_sd,"fall_over_upper_sd":delta/delta_sd,
            "minimum_either_endpoint_bias_for_any_constant":delta/2},
            "calibrated_inverse_Q_coefficient_GeV":coefficient,
            "calibrated_Q2_over_M2_unit_coefficient_M_GeV":q2_scale,
            "held_intermediate_energies":holds,"lattice_nf3":lattice}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    result=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if arg.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3159 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

