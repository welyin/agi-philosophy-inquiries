"""Two neutral contacts: a finite-volume energy splitting from particle-hole spectra."""
import argparse
import cmath
import json
import math
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PI=math.pi


def spectrum(N,n,q,k,d):
    p=[(2*PI*r-2*PI*q*k/12)/N for r in range(N)]
    en=[-2*math.cos(x) for x in p]
    order=sorted(range(N),key=en.__getitem__)
    occ,vac=order[:n],order[n:]
    pairs=[(en[b]-en[a],cmath.exp(1j*(p[b]-p[a])*d)) for a in occ for b in vac]
    return pairs,abs(sum(cmath.exp(1j*p[a]*d) for a in occ)/N)**2


def difference(pairs,N,mult):
    tau_integral=sum(a.imag*b.imag/(x+y) for x,a in pairs for y,b in pairs)
    via_integral=4*(mult/N**2)**2*tau_integral
    def double_excitation(mirror):
        return -(mult/N**2)**2*sum(
            abs(1+a*(b.conjugate() if mirror else b))**2/(x+y)
            for x,a in pairs for y,b in pairs)
    direct=double_excitation(False)-double_excitation(True)
    assert abs(direct-via_integral)<1e-12
    return via_integral


def one_color_fock(N,n,q,k):
    configs=[sum(1<<j for j in sites) for sites in combinations(range(N),n)]
    address={b:i for i,b in enumerate(configs)}
    hop=np.zeros((len(configs),len(configs)),complex)
    for col,b in enumerate(configs):
        for j in range(N):
            l=(j+1)%N
            if b&(1<<j) and not b&(1<<l):
                row=address[b^(1<<j)^(1<<l)]
                minus=sum((b>>s)&1 for s in range(min(j,l)+1,max(j,l)))
                phase=cmath.exp(2j*PI*q*k/12) if l==0 else 1
                hop[row,col]=-phase*(-1)**minus
                hop[col,row]=hop[row,col].conjugate()
    return hop,np.array(configs)


def one_color_energy_interval(N,n,q,k2,d,u):
    a,configs=one_color_fock(N,n,q,4)
    b,_=one_color_fock(N,n,q,k2)
    ea,va=np.linalg.eigh(a)
    eb,vb=np.linalg.eigh(b)
    diag=sum(np.outer((configs>>j)&1,(configs>>j)&1) for j in (0,d))
    def action(v):
        return a@v+v@b.T+u*diag*v
    current=np.outer(va[:,0],vb[:,0])
    basis=[]
    images=[]
    for _ in range(34):
        basis.append(current)
        images.append(action(current))
        candidate=images[-1].copy()
        for _pass in range(2):
            for v in basis:
                candidate-=np.vdot(v,candidate)*v
        size=np.linalg.norm(candidate)
        if size<1e-12:
            break
        current=candidate/size
    projected=np.array([[np.vdot(v,hv) for hv in images] for v in basis])
    _,coeff=np.linalg.eigh((projected+projected.conj().T)/2)
    psi=sum(v*x for v,x in zip(basis,coeff[:,0]))
    # Turn the floating trial into an arbitrary integer vector. All following
    # checks are rational; quality of the floating eigensolver is immaterial.
    B=10**12
    def ints(x,scale):
        return np.rint(x*scale).astype(np.int64).astype(object)
    ar,ai=ints(a.real,B),ints(a.imag,B)
    br,bi=ints(b.real,B),ints(b.imag,B)
    pos,neg=ints(psi.real,10**10),ints(psi.imag,10**10)
    # The only irrational hopping coefficient is sqrt(3)/2.
    im=int(max(abs(ai).max(),abs(bi).max()))
    assert (2*im-1)**2<3*B**2<(2*im+1)**2
    assert F(str(u))*B==int(round(u*B))
    diagonal=int(round(u*B))*diag.astype(object)
    hr=ar@pos-ai@neg+pos@br.T-neg@bi.T+diagonal*pos
    hi=ar@neg+ai@pos+neg@br.T+pos@bi.T+diagonal*neg
    norm=int(np.sum(pos*pos+neg*neg))
    ray=F(int(np.sum(pos*hr+neg*hi)),B*norm)
    variance=F(int(np.sum(hr*hr+hi*hi)),B**2*norm)-ray**2
    assert 0<=variance<F(1,10**12)
    # First excited no-contact energy = -(sqrt(6)+sqrt(2)+sqrt(3)+1)
    # > -6.60. A positive contact raises it. Entry rounding costs <=4N/B.
    matrix_error=F(4*N,B)
    assert ray < F(-715,100) and matrix_error<F(1,1000)
    return [ray-2*variance-matrix_error,ray+matrix_error]


def run(c):
    N,n,q,mult=c["N"],c["n_per_color"],c["color_charge"],c["color_multiplicity"]
    u=c["contact_u_over_J"]
    mu=mult*n/N
    norm=2*mult**2
    rows={}
    for d in c["contact_separations"]:
        ph,g_squared=spectrum(N,n,q,4,d)
        ph8,_=spectrum(N,n,q,8,d)
        coeff=difference(ph,N,mult)
        assert abs(coeff-difference(ph8,N,mult))<1e-12
        gap=min(x for x,_ in ph)
        same_site=mu**2+mult*(n/N)*(1-n/N)
        two_sites=mu**2-mult*g_squared
        variance=2*same_site**2+2*two_sites**2-(2*mu**2)**2
        errbound=2*variance*norm*u/(gap*(gap-norm*u))
        rows[str(d)]={"gap_color_particle_hole_J":gap,"second_order_coefficient":coeff,
                      "contact_variance_at_zero_u":variance,
                      "guaranteed_split_over_u2_in_J_units":[coeff-errbound,coeff+errbound]}
    main=rows[str(c["main_separation"])]
    assert main["guaranteed_split_over_u2_in_J_units"][0]>0
    assert abs(rows[str(N//2)]["second_order_coefficient"])<1e-14
    older=json.loads((HERE/c["single_rings_certificate"]).read_text(encoding="utf-8"))
    previous=older["mobile_onsite_reference"][str(N)]
    margin=min(-previous["triplet_minus_singlet_interval_over_J"][1],
               older["two_spin_sectors"][f"{N},{n}"]["gap_over_J"]-previous["common_one_sided_error_over_J"])
    assert 2*u*mu**2<margin
    strength=c["single_addressed_color_finite_u_over_J"]
    assert 2*strength*(n/N)**2<margin
    same=one_color_energy_interval(N,n,q,4,c["main_separation"],strength)
    opp=one_color_energy_interval(N,n,q,8,c["main_separation"],strength)
    step=10**9
    split=[math.floor((same[0]-opp[1])*step)/step,
           math.ceil((same[1]-opp[0])*step)/step]
    assert split[0]>0
    plus=lambda ka,kb:(1+math.cos(2*PI*q*(ka+kb)/12))/2
    return {"contact_mean":2*mu**2,"isolated_ring_other_sector_margin_J":margin,
            "energy_cost_ceiling_for_candidate_trial_J":2*u*mu**2,"models_by_spacing":rows,
            "contact_u_over_J":u,
            "one_port_finite_u":{"u_over_J":strength,"color_basis_dimension":math.comb(N,n)**2,
                                 "split_interval_J":split,
                                 "trial_contact_cost_J":2*strength*(n/N)**2},
            "oriented_color_charge_product_real_plus_opposite":plus(4,8),
            "oriented_color_charge_product_real_plus_equal":plus(4,4)}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    if isinstance(v,float):
        return 0. if abs(v)<1e-15 else float(f"{v:.11g}")
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    result=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if arg.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
        print("3172 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

