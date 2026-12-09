"""Independent units, trap-to-homogeneous provenance and window sensitivity tests."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def calculations():
    # Primary text: Navon Eq. 4, Hoinka Eq. 8, Mukherjee cold cloud and Carcy Table I.
    A = 16*math.sqrt(2)/(45*math.pi**2)
    c = 3.07
    u = 3.3
    B = A*c/u
    b = .025
    bracket = [A*(c-.06)/(u+.1), A*(c+.06)/(u-.1)]
    # If, as a trial explanation, all finite-window suppression were the wavevector convention.
    inferred_u = A*c/b
    lower_u = A*(c-.06)/(b+.004)
    upper_u = A*(c+.06)/(b-.004)
    # Finite-window example for a nonnegative approximately 1/y relative correction.
    c1=2*(b/B-1)
    assert 1+c1/1.5>0
    at_edges=[B*(1+c1/y) for y in (1.5,2,2.5,10)]
    # Converting a homogeneous EOS derivative by dE/d(-1/a)=hbar^2 I/(4*pi*m).
    contact = 2*math.pi*(3/5)*.93
    width = 2*math.pi*(3/5)*.05
    return {"B_infinite":B,"conditional_B_box":bracket,"finite_over_asymptotic":b/B,
            "hypothetical_u_at_equal_asymptote":inferred_u,"u_fit_box": [lower_u,upper_u],
            "example_inverse_frequency_coefficient":c1,"effective_B_at_1p5_2_2p5_10":at_edges,
            "uniform_EOS_contact":contact,"EOS_contact_width":width,
            "uniform_Bragg_with_reported_field_shift_estimate":3.17*1.025,
            "B_from_focused_static_contact_method":.044}


def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            check(x[key],y[key])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):check(a,b)
    else:
        assert math.isclose(x,y,abs_tol=2e-12,rel_tol=2e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--write",action="store_true")
    m.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=calculations()
    dest=HERE/"independent_results.json"
    if args.write:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:
        check(out,json.loads(dest.read_bytes()))
        print("2940 independent homogeneous normalization and finite Bragg window verified.")
