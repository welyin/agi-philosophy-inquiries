"""History Gram matrix and per-excitation Jacobi majorant for the inclusive n=5 tag."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def radial():
    n=np.arange(-8192,8193)
    length,width,t,shift=128,2,8,9
    k=2*np.pi*n/length
    om=np.hypot(1,k)
    p=np.sinc(n*width/length)**8/(151/315*length/width)
    w=p*(1-(-1.)**n)/(2*om)
    V=float(w.sum())
    C=float(np.sum(w*np.cos(k*shift)*np.cos(om*t)))
    comm=2*float(np.sum(w*np.cos(k*shift)*np.sin(om*t)))
    labels=np.array(list(itertools.product((1,-1),repeat=2)))
    a,b=labels.T
    da,db=a[:,None]-a,b[:,None]-b
    G=np.exp(-((da**2+db**2)*V+2*da*db*C)/8+1j*(a[:,None]+a)*db*comm/8)
    untagged=G/4
    z=np.diag(a)
    tagged=z @ untagged @ z
    y=np.array([[0,-1j],[1j,0]])
    yy=np.kron(y,y)
    old=float(np.trace(untagged @ yy).real)
    new=float(np.trace(tagged @ yy).real)
    assert abs(old+new)<1e-14 and new>0
    return V/4,float(w[n==5][0]/4),old,new


def moment_bounds(mean):
    prob=math.exp(-mean)
    ninth,jac=0.0,0.0
    max_m=36
    for m in range(1,max_m+1):
        prob*=mean/m
        b=[math.sqrt((m-j)*math.comb(2*j+2,2)) for j in range(m)]
        major=max(x+y for x,y in zip([0]+b,b+[0]))
        jac+=prob*major**6
        ninth+=prob*m**9
    n=max_m+1
    first=prob*mean/n*n**9
    ratio=mean/(n+1)*((n+1)/n)**9
    omitted=first/(1-ratio)
    # (2 sqrt(2))^6 = 512.
    return ninth+omitted+1e-13, jac+512*omitted+1e-13


def compute():
    nbar,mean_n5,old,tagged=radial()
    m9,jac=moment_bounds(nbar)
    prev=read("../2892/independent_results.json")
    ktables=read("../2893/results.json")["models"]
    rows={}
    for name in ("A","B"):
        exclusive=prev["massless_leading_joint_Xminus_pair"][name]
        ideal=exclusive*math.exp(nbar)
        k=math.sqrt(ktables[name]["all_momentum_Ksup2_upper"])
        coarse=(2*math.sqrt(2)*k*8)**3*math.sqrt(m9)/6
        err=(k*8)**3*math.sqrt(jac)/6
        assert err<coarse
        delta=err/math.sqrt(ideal)
        dmean=2*delta
        p_low=(math.sqrt(ideal)*(1-2e-12)-err)**2
        p_high=(math.sqrt(ideal)*(1+2e-12)+err)**2
        eta=0.5
        fake=0.0002*eta*p_low
        genuine_fraction=eta*p_low/(eta*p_low+fake)
        robust=tagged-dmean-2*(1-genuine_fraction)-0.0002-0.0002
        # Conditional Hoeffding after heralding, plus a binomial lower-tail bound.
        m=math.ceil(2*math.log(400)/.001**2)
        n=math.ceil((1+1e-11)*2*m/(eta*p_low))
        assert robust>.004 and mean_n5>0
        rows[name]=dict(inclusive_pair_leading=ideal, inclusive_bracket=[p_low,p_high],
                        coarse_third_remainder=coarse, sector_jacobi_third_remainder=err,
                        conditional_mean_error_upper=dmean,
                        worst_false_per_start_if_relative_2e_minus4=fake,
                        lower_loaded_tag_YY_with_response_and_meter_budget=robust,
                        accepted_samples_for_1e_minus3_statistical_width=m,
                        sufficient_starts_for_twice_that_many_expected_genuine=n)
    return dict(meanN=nbar,mean_n5=mean_n5,poisson_ninth_upper=m9,
                square_jacobi_sixth_moment_upper=jac,free_YY=old,
                leading_tag_YY=tagged,rows=rows)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: verify(x[key],y[key])
    else:
        assert np.allclose(x,y,rtol=3e-11,atol=2e-60)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="verify against the saved results (default)")
    mode.add_argument("--write",action="store_true",help="regenerate the independent results")
    res=compute()
    if p.parse_args().write:
        (HERE/"independent_results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    else:
        verify(res,read("independent_results.json"))
    print("2895 relative-window occupations, signed record and higher sectors independently checked")
