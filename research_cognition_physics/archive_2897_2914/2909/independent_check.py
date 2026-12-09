"""Volterra solution with future data, two transverse Gaussian signs and a marginal-only test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"2906"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def binary_entropy(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def calc_surface(n,a,early=True):
    t=np.arange(4*n+1)/n
    u=-t
    def bump(x):
        keep=(x>0)&(x<1)
        f=np.zeros_like(x)
        derivative=np.zeros_like(x)
        q=x[keep]*(1-x[keep])
        f[keep]=np.exp(1-.25/q)
        derivative[keep]=f[keep]*(1-2*x[keep])/(4*q*q)
        return f,derivative
    def ell(x):
        return np.where((x>0)&(x<1),x*(1-x)*(1-2*x),0.)
    def cum(y):
        return np.r_[0,np.cumsum((y[1:]+y[:-1])/(2*n))]
    f1,df1=bump(u+4)
    f2,df2=bump(u+2)
    if not early:
        f1*=0
        df1*=0
    q=(df1*df1+df2*df2)*a*a/36000
    drop=np.zeros_like(t)
    for _ in range(6):
        v=cum(q*(1-drop))
        drop=cum(v)
    r=1-drop
    eta=u-cum(drop*(2-drop)/(r*r))
    response=np.array([[cum(ell(eta+q0)*(v*f+r*df))[-1]
                        for f,df in [(f1,df1),(f2,df2)]] for q0 in [4,2]])
    b=cum(t*r*r*a*a*(df1*df1+df2*df2))[-1]
    y=36000*(4*r[-1]*v[-1]+cum(t*v*v)[-1]-.5*drop[-1]*(2-drop[-1]))
    mod=cum(-eta*r*r*a*a*((v*f1+r*df1)**2+(v*f2+r*df2)**2))[-1]
    return np.r_[b,y,mod,r[-1],response.ravel()]


def result():
    old=read(OLD/"results.json")
    center=old["bypass_overlap_center"]
    old_err=old["bypass_overlap_error"]
    a=.125
    area=64.
    sd=math.sqrt(1/(48*math.pi))
    values=calc_surface(32768,a)
    half=calc_surface(16384,a)
    np.testing.assert_allclose(values,half,rtol=2e-8,atol=5e-11)
    b,y,mod,r=values[:4]
    assert abs(b-y)<2e-8
    response=values[4:].reshape(2,2)
    assert response[0,1]==0 and response[1,0]==0
    def prob(v):
        return (1+math.erf(v*a*math.sqrt(area)/(sd*math.sqrt(2))))/2
    rate=[prob(v) for v in np.diag(response)]
    drop=.008*a*a
    v_max=.002*a*a
    coordinate_error=4*((1-drop)**-2-1)
    overlap_error=2*coordinate_error+drop/2+v_max/4+old_err
    assert max(abs(v-center) for v in np.diag(response))<overlap_error
    e=1-prob(center-overlap_error)+.002
    assert 0<e<.5
    covariance=math.prod(2*p-1 for p in rate)
    info_bits=2*(1-binary_entropy(e)/math.log(2))
    assert info_bits>1
    # If the true fields are complete ideal sign channels, this is an independent sum over 16 outcomes.
    def word_statistics(shared):
        joint=np.zeros((4,4))
        for code in range(4):
            j=np.array([(code>>1)&1,code&1])
            for word in range(4):
                o=np.array([(word>>1)&1,word&1])
                prior=(.5 if j[0]==j[1] else 0) if shared else .25
                joint[code,word]=prior*math.prod(p if x==z else 1-p
                                                 for p,x,z in zip(rate,j,o))
        ret=joint.sum(axis=0)
        corr=ret@[1,-1,-1,1]
        totals=joint.sum(axis=1)[:,None]*ret
        pos=joint>0
        info=(joint[pos]*np.log2(joint[pos]/totals[pos])).sum()
        return corr, info
    sc,si=word_statistics(True)
    ic,ii=word_statistics(False)
    np.testing.assert_allclose([sc,ic],[covariance,0],atol=1e-15)
    assert ii>info_bits and si<1
    one=calc_surface(8192,a,False)
    lookup=next(row for row in old["rows"] if row["area"]==1 and row["amplitude"]==a)
    np.testing.assert_allclose(one[:3],np.asarray(lookup["per_area_B_Y_M_base_and_slope"])[:,0],
                               atol=1e-9,rtol=1e-8)
    return {"B_Y_M":values[:3].tolist(),"r_at_minus4":r,
            "overlap_matrix":response.tolist(),"ideal_match_probabilities":rate,
            "certified_equal_source_sign_correlation_lower_without_conditional_independence":1-4*e,
            "certified_independent_source_sign_absolute_correlation_upper_without_conditional_independence":4*e,
            "ideal_shared_correlation":sc,"ideal_shared_information_bits":si,
            "ideal_independent_information_bits":ii,"marginal_information_lower_bits":info_bits,
            "per_port_all_source_error_upper":e,"analytic_overlap_error":overlap_error}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    obj=result()
    if parser.parse_args().check:
        ref=read(HERE/"independent_results.json")
        assert ref.keys()==obj.keys()
        for k in obj:
            np.testing.assert_allclose(obj[k],ref[k],rtol=1e-9,atol=5e-13)
        print("2909 backward Volterra, one-pulse regression, two-port and memory bounds passed")
    else:
        print(json.dumps(obj,indent=2,allow_nan=False))
