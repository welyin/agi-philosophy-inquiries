"""Uniform positive-U tetramer certificate; all acceptance inequalities are rational."""
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys


def compute():
    mass_t_upper=F(8,5)
    b=F(143,1250)
    assert F(11441419,100000000)>b
    B=F(64)
    # Two copies of the one-electron off-diagonal norm, at most four.
    assert 32*mass_t_upper+2+4+2+4<B
    cv=F(0)
    number=0
    fval=0.
    for i in range(-24,25):
        for j in range(-24,25):
            rr=F(i*i+j*j,16)
            if rr>36:
                continue
            number+=1
            exponent=1-rr
            lower=(1+exponent/64)**64
            cv+=F(i*i,16)*lower
            fval+=i*i/16*math.exp(float(exponent))
    q_one=cv*b*b/4
    q_three=2*b
    u_four=min(q_one/B,q_three/B)
    ut=F(1,320)
    small=F(1,640)
    assert u_four>ut
    two_margin=2*q_one/B-2*ut
    three_margin=q_three/B-ut
    one_margin=q_one/B-2*small
    assert min(two_margin,three_margin,one_margin)>0
    gap=min(one_margin,q_three/B-small)
    # Take L=2^R. For R0=24, sum(1/(8n+4)) >= [R log(2)-log(24.5)]/8.
    exponent=math.ceil((4+32*mass_t_upper/gap)*F(3,2))
    ims=16*mass_t_upper/(F(2,3)*exponent-4)
    assert ims<=gap/2
    return dict(b_certified=float(b), norm_bound=float(B), number_of_kept_links=number,
                Cvx_rational_lower=float(cv), Cvx_direct_sum=float(fval),
                one_direction_W_squared_lower=float(q_one), trimer_W_squared_lower=float(q_three),
                positive_U_open_limit_from_certificate=float(u_four),
                U_both_directions=float(ut),
                dimer_excess_margin_before_IMS=float(two_margin),
                trimer_excess_margin_before_IMS=float(three_margin),
                one_direction_example_U=float(small), one_direction_pre_IMS_margin=float(gap),
                log2_outer_radius_integer=exponent, relative_IMS_upper=float(ims),
                density_check_at_one_over_320_using_reference_minus_point11=1+(2.068-.11)/float(ut))


if __name__=="__main__":
    dest=Path(__file__).with_name("independent_results.json")
    result=compute()
    if sys.argv[1:]==["--check"]:
        previous=json.loads(dest.read_text(encoding='utf8'))
        assert result.keys()==previous.keys()
        for k in result:
            assert math.isclose(result[k],previous[k],rel_tol=1e-13,abs_tol=1e-14), k
        print("3574 independent OK")
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    else:
        raise SystemExit("use --check or no argument")
