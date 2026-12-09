"""Independent timelike threshold positive dispersion and OPAL spacelike-window calculation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def integrate(n):
    alpha=1/137.035999177
    me=0.00051099895069  # GeV
    q1,q2=1.81,6.07
    x,wx=np.polynomial.legendre.leggauss(n)
    x,wx=(x+1)/2,wx/2
    def nodes(a,b):
        y=(a+(b-a)*x)
        tau=y*y
        return 4*np.exp(tau), -np.expm1(-tau), (b-a)*wx*2*y
    def dispersion(a,b):
        z,v2,weight=nodes(a,b)
        # Cluster nodes near the Feynman-parameter endpoint at large timelike energy.
        param=1-x*x
        denom=param*param+np.outer(z,x*x)
        kernel=(param*param*x*x/denom)@(2*x*wx)
        return (alpha/math.pi)**2/12*np.dot(weight,v2**1.5*kernel)
    z,v2,weight=nodes(0,math.sqrt(76))
    s=z*me**2
    finite_q=s*(q2-q1)/((q2+s)*(q1+s))
    opal_shift=2*(alpha/(12*math.pi))*np.dot(weight,v2**1.5*finite_q)
    opal_sigma=math.sqrt(58**2+43**2+30**2)
    sm=460; measured=440
    rigorous=(alpha/math.pi)**2/12*math.log(2)/(2**1.5*192)
    finite=dispersion(math.sqrt(math.log(2)),math.sqrt(math.log(4)))
    total=dispersion(0,math.sqrt(76))
    assert 0<rigorous<finite<total
    massless=alpha/(6*math.pi)*math.log(q2/q1)
    assert abs(opal_shift-massless)<2e-8
    sigma=math.hypot(opal_sigma,8.)
    return dict(equal_two_scalar_a=2*total, one_scalar_8_to_16_me2=finite,
                certified_one_scalar_lower_bound=rigorous,OPAL_two_scalar_shift=opal_shift,
                OPAL_massless_limit=massless,OPAL_exp_width_1e5=opal_sigma,
                OPAL_shift_over_exp_sigma=opal_shift*1e5/opal_sigma,
                OPAL_residuals_in_combined_width=[(measured-sm)/sigma,
                                                   (measured-sm-opal_shift*1e5)/sigma])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=integrate(160)
    finer=integrate(256)
    for key in result:
        np.testing.assert_allclose(result[key],finer[key],rtol=3e-9,atol=2e-18)
    target=Path(__file__).with_name('independent_results.json')
    if args.check:
        old=json.loads(target.read_text(encoding='utf8'))
        assert old.keys()==result.keys()
        for key in result:
            np.testing.assert_allclose(old[key],result[key],rtol=2e-10,atol=2e-17)
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
