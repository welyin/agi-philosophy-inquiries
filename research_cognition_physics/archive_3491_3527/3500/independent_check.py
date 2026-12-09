"""Finite-q four-port traces and sharp three-sample relative tolerance."""

import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


def trace_terms():
    unit=np.eye(2)
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    gamma=[np.eye(4)]+[np.kron(x,s) for s in (x,y,z)]+[np.kron(z,unit)]
    probes=[gamma[2],gamma[4],gamma[1]@gamma[2]@gamma[4]]
    terms=[]
    for p,v in enumerate(probes):
        for s,w in enumerate(probes):
            for i,g in enumerate(gamma):
                for j,h in enumerate(gamma):
                    c=np.trace(g@v@h@w.conj().T)/4
                    if abs(c)>1.e-12:
                        assert abs(c.imag)<1.e-14
                        terms.append((p,s,i,j,float(c.real)))
    return terms


def sample(m,n,qs,terms):
    k=(np.arange(n)+.5)*math.pi/n
    ky,kz=np.ix_(k,k)
    sy,sz=np.sin(ky),np.sin(kz)
    cy=np.cos(ky)
    wbase=m+3-cy-np.cos(kz)
    result=np.zeros(2+len(qs))
    for kx in k:
        w=wbase-math.cos(kx)
        e=np.sqrt(math.sin(kx)**2+sy**2+sz**2+w**2)
        t0=2*(1-((sy*cy+w*sy)/e)**2)
        result[0]+=np.mean(1-w/e)
        result[1]+=np.mean(t0/(4*e**3))
        for h,q in enumerate(qs):
            ends=[]
            for sign in (1,-1):
                sx=math.sin(kx+sign*q/2)
                wt=wbase-math.cos(kx+sign*q/2)
                et=np.sqrt(sx*sx+sy*sy+sz*sz+wt*wt)
                ends.append(([1.,sign*sx/et,sign*sy/et,sign*sz/et,sign*wt/et],et))
            (left,ep),(right,em)=ends
            coeff=(cy,sy,math.cos(kx)*cy*math.sin(q/2))
            trace=sum(value*coeff[p]*coeff[s]*left[i]*right[j] for p,s,i,j,value in terms)
            result[2+h]+=np.mean(t0/e-2*trace/(ep+em))/(2*math.sin(q/2))**2
    result/=n
    values=result[2:]
    next_order=(4*values[1:]-values[:-1])/3
    last=(16*next_order[1:]-next_order[:-1])/15
    return {"mass":m,"n":float(result[0]),"epsilon":float(result[1]),"M_finite_q":values.tolist(),
            "M_extrapolations":last.tolist(),"magnetic":float(last[-1])}


def audit(samples):
    occ=np.array([s["n"] for s in samples])
    t=(occ[1]-occ[2])/(occ[0]-occ[2])
    coeffs=[np.array([s["magnetic"]/(1+s["mass"])-s["epsilon"],1/(1+s["mass"])]) for s in samples]
    low,mid,high=coeffs
    num=np.convolve(low,high)
    den=np.convolve(mid,t*high+(1-t)*low)
    gap=num-den
    discr=gap[1]**2-4*gap[0]*gap[2]
    limit=num[-1]/den[-1]
    signed=num-limit*den
    assert discr<0 and np.all(gap<0) and np.all(signed[:2]<0)
    trials=[]
    for b in (0.,.02,1.,1000.):
        target=np.array([c@[1,b] for c in coeffs])
        harmonic=1/(t/target[0]+(1-t)/target[2])
        delta=(target[1]-harmonic)/(target[1]+harmonic)
        endpoint=(1+delta)*target
        slope=(1/endpoint[2]-1/endpoint[0])/(occ[0]-occ[2])
        empty=1/endpoint[0]+slope*occ[0]
        realized=1/(empty-slope*occ)
        error=realized/target-1
        assert min(empty-slope*occ)>0 and np.allclose(error,[delta,-delta,delta])
        trials.append({"B":b,"targets":target.tolist(),"harmonic_endpoint_ceiling":harmonic,
                       "best_common_relative_tolerance":delta,"achieving_unit_dipole_spring":[empty,slope],
                       "signed_relative_errors":error.tolist()})
    return {"weight_on_light_endpoint":t,"D_constant_linear_B":np.array(coeffs).tolist(),
            "gap_numerator_increasing_B_powers":gap.tolist(),"discriminant":discr,
            "max_H_over_Dmid_as_B_goes_to_infinity":limit,
            "num_minus_limit_den_constant_and_linear":signed[:2].tolist(),
            "sharp_infimum_relative_tolerance_all_nonnegative_B":(1-limit)/(1+limit),"finite_B_examples":trials}


def bounded_readouts(samples):
    # A measurement-tolerance audit. The box is an input tolerance, not an extrapolation theorem.
    I=runpy.run_path(str(Path(__file__).resolve().parents[1]/"../archive_3387_3421/3415"/"independent_check.py"))["I"]
    width=2.e-6
    def box(x):
        return I(x-width,x+width)
    law=[]
    one=I(1.)
    occ=[box(s["n"]) for s in samples]
    t=(occ[1]+-occ[2])*(occ[0]+-occ[2]).reciprocal()
    for s in samples:
        b=I(1+s["mass"]).reciprocal()
        law.append([box(s["magnetic"])*b+-box(s["epsilon"]),b])
    L,M,H=law
    def product(a,b):
        return [a[0]*b[0],a[0]*b[1]+a[1]*b[0],a[1]*b[1]]
    num=product(L,H)
    den=product(M,[t*H[i]+(one+-t)*L[i] for i in range(2)])
    gap=[a+-b for a,b in zip(num,den)]
    disc=gap[1]*gap[1]+-(I(4.)*gap[0]*gap[2])
    limit=num[2]*den[2].reciprocal()
    bound=(one+-limit)*(one+limit).reciprocal()
    normalized=[(num[i]+-(limit*den[i])) for i in (0,1)]
    assert disc.hi<0 and max(v.hi for v in gap+normalized)<0
    assert bound.lo>.014
    return {"per_input_absolute_box":width,"gap_coefficients":[v.as_list() for v in gap],
            "discriminant":disc.as_list(),"sharp_infimum_interval":bound.as_list(),
            "limit_comparison_coefficients":[v.as_list() for v in normalized]}


def run():
    qs=[.12,.06,.03,.015]
    terms=trace_terms()
    rows=[]
    for mesh in (32,56):
        samples=[sample(m,mesh,qs,terms) for m in (.25,.5,.8)]
        rows.append({"positive_half_axis_grid":mesh,"samples":samples,"audit":audit(samples)})
    return {"q_values":qs,"nonzero_clifford_trace_terms":len(terms),"rows":rows,
            "bounded_measurement_tolerance":bounded_readouts(rows[-1]["samples"])}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-8,abs_tol=2.e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result=run()
    path=Path(__file__).with_name("independent_results.json")
    if cli.parse_args().check:
        assert close(result,json.loads(path.read_text(encoding="utf-8")))
        print("3500 independent finite-q and minimax check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
