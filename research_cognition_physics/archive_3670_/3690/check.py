"""Finite-angle asymmetric pair production and a velocity-independent beam average."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def energy(p, b, m):
    chord = 2*b*np.sin(p/(2*b))
    return math.sqrt(m*m+chord@chord)


def exact(n,t,phi,q,b,m,kappa):
    n=np.asarray(n,dtype=float)
    n/=np.linalg.norm(n)
    u=np.cross(n,np.eye(3)[abs(n).argmin()])
    u/=np.linalg.norm(u)
    v=np.cross(n,u)
    tangent=u*math.cos(phi)+v*math.sin(phi)
    lo,hi=.002*q*q/b,.08*q*q/b
    w=q-kappa*q**3/b**2
    for _ in range(58):
        r=(lo+hi)/2
        p=t*q*n+r*tangent
        l=(t-1)*q*n+r*tangent
        if energy(p,b,m)+energy(l,b,m)>w:
            hi=r
        else:
            lo=r
    ep,el=energy(p,b,m),energy(l,b,m)
    assert abs(ep+el-w)<1e-9
    def symbol(k):
        return np.r_[b*np.sin(k/b),2*b*np.sin(k/(2*b))**2,m]
    a,bb=symbol(p)/ep,symbol(l)/el
    mid=(p+l)/(2*b)
    components=[]
    for pol in (u,v):
        f=pol*np.sinc(q*n/(2*np.pi*b))
        components.append(np.r_[f*np.cos(mid),f*np.sin(mid),0.])
    ws=np.array(components)
    gram=2*((1+a@bb)*(ws@ws.T)-np.outer(ws@a,ws@bb)-np.outer(ws@bb,ws@a))
    smin=np.linalg.eigvalsh(gram)[0]
    j=tangent@(b*np.sin(p/b)/ep+b*np.sin(l/b)/el)
    return [r,b*r/q**2,j,r*smin/j]


def calculate():
    cfg=read(HERE/"inputs.json")
    qlo,qhi=cfg["momentum_MeV"]
    blo,bhi=cfg["bandwidth_MeV"]
    tlo,thi=cfg["slow_longitudinal_fraction"]
    ylo,yhi=cfg["transverse_radius_in_units_q_squared_over_B"]
    klo,khi=cfg["cubic_coefficient"]
    m=read(HERE/cfg["matter"])["reference_electron_mass_MeV"]
    alpha=read(HERE/cfg["charge"])["fine_structure"]
    hc=cfg["hbar_c_MeV_m"]
    h=qhi/blo
    rmax=yhi*h
    us=math.hypot(thi,rmax)
    uf=math.hypot(1-tlo,rmax)
    es=math.hypot(us,m/qlo)
    soft_lower=tlo*(1-(us*h)**2/24)
    fast_lower=(1-thi)*(1-(uf*h)**2/24)
    terr=1-(uf*h)**2/30
    radial_cost=((m*bhi/qlo**2)**2+ylo**2)/(2*tlo*(1-tlo))
    gain=terr*(thi**3+(1-thi)**3)/72
    inner_margin=gain-khi-radial_cost
    outer_margin=(yhi**2/(es+thi)
                  -us**4/(12*tlo)-uf**4/(12*(1-thi)))
    # Normalizing the derivative error to r*(1/E_s+1/E_f)
    err_A=(us**3/soft_lower+uf**3/fast_lower)/6
    frac=err_A*es*h/ylo
    assert inner_margin>0 and outer_margin>0 and 0<frac<1
    sinc=np.sinc(h/(2*np.pi))
    radial_spin=sinc**2*m*m/((1+frac)*es*qhi)
    gamma=alpha*(thi-tlo)*radial_spin
    ell=hc/gamma
    A=cfg["beam_length_m"]/ell
    # Bounds inherited from the frozen symmetric-pair and diagonal charge trials
    s=read(HERE/cfg["weak_window"])["outgoing_charge_momentum_MeV"]
    csoft=s*(1-s*s/(72*blo**2))
    loose_k=(1+s/qlo)**3/72+m*m*bhi**2/(2*csoft*qlo**3)
    cone=math.radians(10)
    fast_component=math.cos(cone)-ylo*h/(1-thi)*math.sin(cone)
    gain_cone=terr*(1-thi)**3*fast_component**4/24
    mean_v=1+loose_k*(qlo**3/blo**2)/(qhi-qlo)
    avg_surv=mean_v/(math.e*A)
    assert gain_cone-loose_k-radial_cost>0 and avg_surv<.01
    samples=np.array([exact(n,t,phi,q,b,m,k)
                      for n in ([1,0,0],[1,1,0],[1,1,1],[7,-2,3])
                      for t,phi,q,b,k in [(tlo,.6,qlo,bhi,khi),
                                          (thi,.21,qhi,blo,klo),(.016,1.1,40000,870000,.012)]])
    assert (samples[:,1].min()>ylo and samples[:,1].max()<yhi
            and samples[:,-1].min()>radial_spin)
    return {"all_directions":{"close_equal_share_minimum_margin_over_qh2":klo-1/96,
                              "inner_shell_margin_over_qh2":inner_margin,
                              "outer_shell_margin_over_qh2":outer_margin,
                              "relative_radial_gradient_error":frac,
                              "r_spin_over_J_lower_MeV":radial_spin,
                              "width_lower_MeV":gamma,"mean_free_path_upper_m":ell,
                              "optical_depth_lower_1mm":A,"survival_upper_1mm":math.exp(-A)},
            "weak_pole_family_axis_cone":{"maximum_effective_cubic":loose_k,
                          "inner_shell_margin_over_qh2":gain_cone-loose_k-radial_cost,
                          "uniform_momentum_mean_group_speed_upper":mean_v,
                          "mean_survival_upper_1mm":avg_surv,
                          "rate_fraction_sufficient_for_mean_survival_lt_one_percent":avg_surv/.01},
            "spot_checks":{"number":len(samples),"minmax_radius_MeV":[samples[:,0].min(),samples[:,0].max()],
                           "minimum_r_spin_over_J_MeV":samples[:,-1].min()}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=calculate()
    if args.check:
        compare(out,read(HERE/"results.json"))
        print("3690 asymmetric shell, spin lower bound and ensemble transport verified")
    else:
        print(json.dumps(out,indent=2))
