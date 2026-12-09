"""Independent 2921 quadrupole force, all paths, port and interval audits."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MU, GM, H, L = 1.e6, 4.e-5, .02, .02
RI, RO, RM = .125, .15, .1375
I1 = math.atanh(H)/H
I3 = 1/(1-H**2)**2
BH, BC = 100., 500.


def nodes(n, a, b):
    x,w = np.polynomial.legendre.leggauss(n)
    return (b+a+(b-a)*x)/2, (b-a)*w/2


def terms(a, r):
    t = a*GM*I3/(5*r**3)
    lapse = 1-GM*I1/r
    wx, wz = math.sqrt(1+t), math.sqrt(1-2*t)
    d = 3*t/(wx+wz)
    return t, lapse, wx, wz, d


def force(a, r):
    t, n, wx, wz, d = terms(a,r)
    # x-odd minus z-odd branch, from their extra position variances.
    proper = 1.5*t/r*(1/wx+2/wz)
    return proper, n*proper-GM*I1/r**2*d


def literal_source_force(a, r):
    # Independent integral with finite source radii, actual two positions +/-x/2,
    # and first-excitation probability density z_j^2 times the same Gaussian.
    _,_,wx,wz,_=terms(a,r)
    ct,wt=nodes(12,-1,1)
    phi=2*math.pi*(np.arange(20)+.2)/20
    z=np.repeat(ct,len(phi))
    angle=np.tile(phi,len(ct))
    nx=np.sqrt(1-z*z)
    n=np.array([nx*np.cos(angle),nx*np.sin(angle),z]).T
    sw=np.repeat(wt/(2*len(phi)),len(phi))*(1+a*(3*z*z-1)/2)
    gn,gw=np.polynomial.hermite.hermgauss(4)
    ijk=np.array(list(itertools.product(range(len(gn)), repeat=3)))
    zeta=math.sqrt(2)*gn[ijk]
    rel=zeta/np.sqrt(2*MU*np.array([wx,wx,wz]))
    dw=np.prod(gw[ijk]/math.sqrt(math.pi),axis=1)*(zeta[:,0]**2-zeta[:,2]**2)
    vr,wr=nodes(5,1-H,1+H)
    values=[]
    for v,w in zip(vr,wr):
        p=rel/(2*r*v)
        dot=p@n.T
        sq=np.sum(p*p,axis=1)[:,None]
        pos=(1-dot)/(1-2*dot+sq)**1.5
        neg=(1+dot)/(1+2*dot+sq)**1.5
        values.append(-4*MU*GM/r**2*w/(2*H*v)*float(dw@((.5*(pos+neg)-1)@sw)))
    return math.fsum(values)


def p_one(beta, d):
    return 1/(1+math.exp(beta*d))


def extrema_products(xs, ys):
    v=[x*y for x in xs for y in ys]
    return min(v),max(v)


def certified_intervals(row, budgets):
    dk, dn, db = [budgets[k] for k in ("proper_gap_error","lapse_error","inverse_temperature_error")]
    ds=[max(0,q-dk) for q in row["proper"]], [q+dk for q in row["proper"]]
    lower, upper=ds
    ns=[terms(row["a"],r)[1] for r in (RI,RO)]
    kl=[(n-dn)*k for n,k in zip(ns,lower)]
    ku=[(n+dn)*k for n,k in zip(ns,upper)]
    occ_low=[p_one(b+db,d) for b,d in zip((BH,BC),upper)]
    occ_high=[p_one(b-db,d) for b,d in zip((BH,BC),lower)]
    dp=2*budgets["mean_label_error_per_contact"]+budgets["signed_label_sampling_halfwidth"]
    pinterval=(occ_low[0]-occ_high[1]-dp,occ_high[0]-occ_low[1]+dp)
    w=extrema_products([kl[0]-ku[1],ku[0]-kl[1]],pinterval)
    q=extrema_products([kl[1],ku[1]],pinterval)
    return dict(positive_work_lower=w[0]-budgets["radial_cycle_additive_error"],
                positive_work_upper=w[1]+budgets["radial_cycle_additive_error"],
                cold_heat_lower=q[0]-budgets["bath_mean_additive_error"],
                cold_heat_upper=q[1]+budgets["bath_mean_additive_error"])


def row(a, budgets):
    values=[terms(a,r) for r in (RI, RO)]
    di,do=[v[-1] for v in values]
    ki,ko=[v[1]*v[-1] for v in values]
    ih,ic=p_one(BH,di),p_one(BC,do)
    rs,wr=nodes(12,RI,RO)
    paired=float(sum(w*force(a,r)[1] for r,w in zip(rs,wr)))
    assert abs(paired-(ki-ko))<1e-16
    ps=[0.,0.,0.]
    work=heat_hot=heat_cold=final=0.
    for z,x,y in itertools.product(range(2),repeat=3):
        p=(ic if z else 1-ic)*(ih if x else 1-ih)*(ic if y else 1-ic)
        hot=ki*(x-z)
        cold=ko*(x-y)
        gross=paired*(x-y)
        end=ki*(y-z)
        assert abs(hot-cold-gross-end)<1e-16
        ps[x-y+1]+=p
        work+=p*gross
        heat_hot+=p*hot
        heat_cold+=p*cold
        final+=p*end
    result=dict(a=a, proper=[di,do], actual_signed_force_work=paired,
                work=work, cold_received=heat_cold, hot_supplied=heat_hot, end_change=final,
                path_sign_prob=ps, middle_proper_force=force(a,RM)[0])
    result["read_intervals"]=certified_intervals(result,budgets)
    return result


def contact(min_d):
    # Alternative finite bounded xz-only implementation; selective resonance is
    # additionally certified to this precision in situ independently of the gap model.
    b, detune, area = 1e-8, 1e-15, 1e-5
    m_bound=.00249
    tau=(math.pi/2+area)/(b*m_bound)
    v=b+detune/2
    active_gap=1.98
    active_side=2*v/active_gap
    active_bad=active_side**2+(b*tau*active_side+detune*tau/2+area)**2
    inactive_bad=(2*v/(2*min_d))**2
    lower_w=math.sqrt(1-2*GM*I3/(5*RI**3))
    z=.015*math.sqrt(MU*lower_w/3)
    nodal_tail=(3+2*z/math.sqrt(math.pi))*math.exp(-z*z)
    trial_excess=nodal_tail/(2*MU*.005**2*(1-nodal_tail))
    return dict(position_gate_norm=b, detuning_in_situ=detune, area_error=area,
                certified_min_xz_matrix_element=m_bound, longest_time=tau,
                active_bad_probability=active_bad, inactive_bad_probability=inactive_bad,
                smallest_wrong_pair_separation=2*min_d, one_odd_tail=nodal_tail,
                odd_wall_endpoint_energy_bound=trial_excess,
                prior_excess_for_reinitialized_odd_sector=1e-17,
                two_loaded_gate_allowance=2*(max(active_bad,inactive_bad)+math.sqrt(1e-17/1.98)))


def make():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert [cfg["hot_inverse_temperature"], cfg["cold_inverse_temperature"]]==[BH,BC]
    vals=[row(a,cfg) for a in cfg["anisotropies"]]
    for v in vals[:-1]:
        assert v["read_intervals"]["positive_work_lower"]>0
    heldout=next(v for v in vals if v["a"]==cfg["heldout_anisotropy"])
    direct=literal_source_force(heldout["a"],RM)
    assert abs(direct-heldout["middle_proper_force"])<2e-12
    ks=[1.5*terms(1,r)[0] for r in (RI,RO)]
    slope=sum(sign*terms(1,r)[1]*k for sign,r,k in zip((1,-1),(RI,RO),ks))
    efficiency=(BC*ks[1]-BH*ks[0])/4
    tiny=row(1e-5,cfg)
    assert abs(tiny["work"]/1e-10-slope*efficiency)<1e-9
    return dict(rows=vals, literal_two_constituent_mid_radius=RM,
                heldout_literal_newton_force=direct, heldout_covariance_force=heldout["middle_proper_force"],
                signed_slope=slope, weak_mean_coefficient=slope*efficiency,
                weak_cold_coefficient=terms(1,RO)[1]*ks[1]*efficiency,
                finite_position_contact=contact(vals[-2]["proper"][1]))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-15)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    cfg=arg.parse_args()
    out=HERE/"independent_results.json"
    results=make()
    if cfg.check:
        assert close(results,json.loads(out.read_text(encoding="utf8")))
        print("PASS: odd two-body forces, all energy paths, held-out and small-source limits")
    else:
        out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
