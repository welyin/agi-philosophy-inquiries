"""Finite e+ e- phase space source, ideal plasma stress and the 6 to 4 MeV clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PI=math.pi


def interval(order,a,b):
    x,w=np.polynomial.legendre.leggauss(order)
    return (a+b)/2+(b-a)*x/2,(b-a)*w/2


def thermodynamics(T,mass,cfg,y,dy):
    # rho/T^4, P/T^4 and (d rho/dT)/T^3.
    def massive(m,deg,bose):
        ep=np.sqrt(y*y+(m/T)**2)
        f=1/np.expm1(ep) if bose else 1/(np.exp(ep)+1)
        fac=deg/(2*PI**2)*dy*y*y
        return np.array([sum(fac*ep*f),sum(fac*y*y*f/(3*ep)),
                         sum(fac*ep**2*f*(1+f if bose else 1-f))])
    rad=(2+6*7/8)*PI**2/30
    stats=rad*np.array([1,1/3,4])+massive(cfg['electron_mass_MeV'],4,False)
    if mass is not None:
        stats+=massive(mass,2*cfg['scalar_species'],True)
    H=math.sqrt(8*PI*stats[0]/3)*T**2/cfg['planck_mass_MeV']
    cooling=cfg['hbar_MeV_s']*stats[2]/(3*T*H*(stats[0]+stats[1]))
    return stats,H,cooling


def production(T,u,cfg,y,dy,mu,dmu):
    xe=cfg['electron_mass_MeV']/T
    xs=xe*u
    E=np.sqrt(y*y+xe*xe)
    w=dy*y*y/(PI**2*E*(np.exp(E)+1))
    EE=np.outer(E,E)
    PP=np.outer(y,y)
    angular=np.zeros_like(EE)
    for c,wc in zip(mu,dmu):
        z=2*(xe*xe+EE-c*PP)
        angular+=wc/2*(1-4*xs*xs/z)**1.5*(1+2*xe*xe/z)
    coeff=PI/(6*cfg['alpha_inverse']**2)*u**2
    gamma=coeff*T**4*(w@angular@w)
    # A proved lower bound on the same rate, from T<=p_i<=2T, cos(angle)<=0.
    n_shell=7*T**3/(3*PI**2*(1+math.exp(math.sqrt(4+xe*xe))))
    gamma_floor=coeff*n_shell**2/(2*T**2*(4+xe*xe))*(1-2*xs*xs)**1.5
    assert 0<gamma_floor<gamma
    return gamma,gamma_floor


def evaluate(cfg,order):
    y,dy=interval(order,0,42)
    cs,dc=interval(order//2,-1,1)
    Ts,dT=interval(32,*cfg['temperature_interval_MeV'])
    normal_time=sum(w*thermodynamics(T,None,cfg,y,dy)[2] for T,w in zip(Ts,dT))
    rows=[]
    for u in cfg['charges']:
        ms=u*cfg['electron_mass_MeV']; T=5.
        s0,H0,_=thermodynamics(T,None,cfg,y,dy)
        s1,H1,_=thermodynamics(T,ms,cfg,y,dy)
        Hcap=math.sqrt(8*PI**3*14.75/90)*T**2/cfg['planck_mass_MeV']
        neq_max=cfg['zeta3']*T**3/PI**2
        actual,floor=production(T,u,cfg,y,dy,cs,dc)
        full_time=sum(w*thermodynamics(tt,ms,cfg,y,dy)[2] for tt,w in zip(Ts,dT))
        floor_exposure=0.
        for tt,ww in zip(Ts,dT):
            xb=cfg['electron_mass_MeV']/tt
            shell=7*tt**3/(3*PI**2*(1+np.exp(np.sqrt(4+xb*xb))))
            rate=PI/(6*cfg['alpha_inverse']**2)*u**2*shell**2/(2*tt**2*(4+xb*xb))*(1-2*(ms/tt)**2)**1.5
            cool=thermodynamics(tt,ms,cfg,y,dy)[2]
            floor_exposure+=ww*cool*rate/(cfg['hbar_MeV_s']*cfg['zeta3']*tt**3/PI**2)
        # If both scalar activities e^(E/T) f/(1+f) stay below 1/2, the inverse
        # pair current cannot cancel even the finite-shell floor. Bound a short residence.
        low,high=cfg['temperature_interval_MeV']
        rho_hot=thermodynamics(high,None,cfg,y,dy)[0][0]*high**4
        cool_cap=14.75*PI**2/30*low**4
        Hmax=math.sqrt(8*PI**3*14.75/90)*high**2/cfg['planck_mass_MeV']/cfg['hbar_MeV_s']
        residence=math.log(rho_hot/cool_cap)/(4*Hmax)
        _,floor_low=production(low,u,cfg,y,dy,cs,dc)
        test_time=1e-4
        nrel_high=cfg['zeta3']*high**3/PI**2
        min_fraction=(.75*floor_low/nrel_high/cfg['hbar_MeV_s']
                      *(-math.expm1(-3*Hmax*test_time))/(3*Hmax))
        assert residence>test_time and min_fraction>1
        rows.append(dict(charge=u,mass_eV=ms*1e6,minimum_hot_residence_seconds=residence,
                         underpopulation_test_seconds=test_time,
                         forced_fraction_if_dilute=min_fraction,gamma_pair_MeV4=actual,
                         shell_lower_MeV4=floor,empty_source_over_nrel_Hcap=actual/(neq_max*Hcap),
                         finite_shell_over_nrel_Hcap=floor/(neq_max*Hcap),shell_opportunities=floor_exposure,
                         H_baseline_per_second=H0/cfg['hbar_MeV_s'],H_new_per_second=H1/cfg['hbar_MeV_s'],
                         H_ratio=H1/H0,equilibrium_delta_neutrino_species=(s1[0]-s0[0])/(7*PI**2/120),
                         duration_6_to_4_seconds=full_time))
    return dict(baseline_duration_seconds=normal_time,temperature_for_rates_MeV=5,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    cfg=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    result=evaluate(cfg,64)
    other=evaluate(cfg,92)
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a: compare(a[key],b[key])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b): compare(x,y)
        else:
            np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-21)
    compare(result,other)
    dest=HERE/'results.json'
    if args.check:
        compare(result,json.loads(dest.read_text(encoding='utf8')))
    else:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
