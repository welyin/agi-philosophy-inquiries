"""Checkerboard f-sum, density harmonics, and same-H stationary counterexamples."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def ordered_case(a,t,grid):
    x,z=np.meshgrid(np.arange(grid)*2*np.pi/grid,np.arange(grid)*2*np.pi/grid,
                    indexing="ij")
    f=np.cos(x)*np.cos(z)
    X,Z=np.cos(2*x),np.cos(2*z)
    density=1+a*f+t*(X*Z-(X+Z)/4)
    grad2=np.sin(x)**2*np.cos(z)**2+np.cos(x)**2*np.sin(z)**2
    assert density.min()>0
    avg=lambda obs:float(np.mean(obs*density))
    ans=[avg(f),avg(f*f),avg(X*Z),avg(grad2)]
    assert np.allclose(ans,[a/4,1/4,t/4,.5*(1-t/4)],atol=1e-14)
    return ans


def same_H(a,t,pop):
    # Input support |p_x|,|p_z|<=1. One application of f is EXACT in this larger basis.
    mom=np.array(list(itertools.product(range(-2,3),repeat=2)))
    pts={tuple(p):i for i,p in enumerate(mom)}
    en=(mom*mom).sum(1)
    rho=np.diag(np.array([pop[e] if max(abs(p))<=1 else 0. for p,e in zip(mom,en)]))
    def pair(u,v,c):
        i,j=pts[u],pts[v]
        assert en[i]==en[j]
        rho[i,j]=rho[j,i]=c
    for x in (1,-1):
        for z in (1,-1):
            pair((x,0),(0,z),a/8)
    pair((1,0),(-1,0),-t/8)
    pair((0,1),(0,-1),-t/8)
    pair((1,1),(-1,-1),t/4)
    pair((1,-1),(-1,1),t/4)
    occupations=[]
    for energy in sorted(set(en)):
        inds=np.flatnonzero(en==energy)
        eig=np.linalg.eigvalsh(rho[np.ix_(inds,inds)])
        assert eig.min()>-1e-13
        occupations.append((float(eig.min()),float(eig.max())))
    assert all(x[0]+1e-12>=y[1] for x,y in zip(occupations,occupations[1:]))
    D=np.abs(mom[:,None,:]-mom[None,:,:])
    f=(D==1).all(axis=2)/4
    c22=(D==2).all(axis=2)/4
    H=np.diag(en)
    assert np.max(abs(H@rho-rho@H)) < 1e-14
    comm=H@f-f@H
    m1=.5*np.trace(rho@(f@comm-comm@f))
    # Resolve the signed spectral sum by projecting on exact energy shells.
    weights={}
    for energy in sorted(set(en)):
        initial=np.flatnonzero(en==energy)
        source=rho[np.ix_(initial,initial)]
        for end in sorted(set(en)):
            final=np.flatnonzero(en==end)
            v=f[np.ix_(initial,final)]
            de=int(end-energy)
            weights[de]=weights.get(de,0.)+np.trace(source@v@v.T)
    assert abs(m1-sum(de*s for de,s in weights.items()))<1e-13
    assert all(weights.get(de,0)+1e-14>=weights.get(-de,0) for de in weights if de>0)
    ans=[np.trace(rho@f),np.trace(rho@f@f),np.trace(rho@c22),m1]
    assert np.allclose(ans,[a/4,.25,t/4,.5*(1-t/4)],atol=1e-14)
    return ans


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    p=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    recoil=p["reported_two_recoils_over_h_kHz"]/2
    phi=p["proposed_phase_kick_rad"]
    a,t=p["ordered_product_density_parameters_a_t"]
    order=[ordered_case(a,s*t,p["periodic_quadrature_grid"]) for s in (-1,1)]
    a,t=p["stationary_same_H_density_parameters_a_t"]
    stat=[same_H(a,s*t,p["stationary_plane_wave_population_per_mode_by_shell"])
          for s in (-1,1)]
    result={"column_order":["<f>","<f^2>","<cos(2kx)cos(2kz)>","M1/Er per particle"],
            "uniform_sum_rule_over_Nh_kHz":recoil/2,
            "single_pole_passive_weight_upper_if_uniform":(recoil/2)/
                p["reported_zero_pump_Bogoliubov_energy_over_h_kHz"],
            "ordered_negative_then_positive_harmonic":np.round(order,10).tolist(),
            "same_H_stationary_negative_then_positive_harmonic":np.round(stat,10).tolist(),
            "opposite_kick_mean_energy_over_Nh_Hz_ordered":
                [round(x[-1]*recoil*1000*phi**2,8) for x in order],
            "opposite_kick_mean_energy_over_Nh_Hz_uniform":round(recoil*500*phi*phi,8)}
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
        print("3871 independent results verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
