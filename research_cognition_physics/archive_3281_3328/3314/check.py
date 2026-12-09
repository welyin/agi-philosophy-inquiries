"""One complex scalar loop with two fixed physical source conventions."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def evaluate(cfg, order):
    x, w = np.polynomial.legendre.leggauss(order)
    y=(1-x*x)/4
    def H(z, zeta):
        return float((w/2)@((zeta-2*y)*np.log1p(z*y)))
    def moment(j):
        return math.factorial(j)**2/math.factorial(2*j+1)
    z1,z2=cfg["spacelike_match"]
    z3=cfg["heldout_spacelike"]
    shell=-cfg["neutral_mass_over_charged"]**2
    u=-2*math.sqrt(cfg["lambda"])*cfg["charged_mass"]
    factor=u/(16*math.pi**2)
    data=[]
    for xi in cfg["improvement_coefficients"]:
        slope=xi*moment(1)-2*moment(2)
        quadratic=-(xi*moment(2)-2*moment(3))/2
        test_z=.002
        remainder_bound=test_z**3*(abs(xi)*moment(3)+2*moment(4))/3
        assert abs(H(test_z,xi)-(test_z*slope+test_z**2*quadratic))<=remainder_bound+1e-17
        # In this demonstration the two independent ports set F_E(z1)=0
        # and use only a constant counterterm; neither choice is a flat-space theorem.
        shell_after_one=H(shell,xi)-H(z1,xi)
        residue=3*(cfg["neutral_mass_over_charged"]*cfg["charged_mass"])**4*(factor*shell_after_one)**2
        def interpolation_error(z):
            return H(z,xi)-H(z1,xi)-(z-z1)*(H(z2,xi)-H(z1,xi))/(z2-z1)
        data.append({"zeta":xi,"low_z_slope":slope,"low_z_quadratic":quadratic,
                     "H":{str(z):H(z,xi) for z in (z1,z2,z3,shell)},
                     "pole_trace_residue_one_match":residue,
                     "double_match_remainders_at_z3_and_shell":[interpolation_error(z3),interpolation_error(shell)]})
    residual=[data[1]["double_match_remainders_at_z3_and_shell"][i]-
              data[0]["double_match_remainders_at_z3_and_shell"][i] for i in (0,1)]
    return {"normalization_u_over_16pi2":factor,"cases":data,
            "alternative_minus_minimal_after_two_matches_dimensionless":residual,
            "alternative_minus_minimal_form_factor_after_two_matches":[factor*a for a in residual],
            "coefficient_of_extra_quadratic_contact_at_shell":(shell-z1)*(shell-z2)}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    params=json.loads((HERE/"inputs.json").read_bytes())
    res=evaluate(params,96)
    assert close(res,evaluate(params,48))
    out=HERE/"results.json"
    if parser.parse_args().check:
        assert close(res,json.loads(out.read_bytes()))
        print("3314 mixed curvature, two subtraction ports and neutral pole checks passed")
    else:
        out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf8")
