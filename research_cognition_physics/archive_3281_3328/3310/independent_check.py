"""An isospectral clamped partner can give a different force on a real piston."""
import argparse
import json
from itertools import product
from math import exp, sqrt, sin, cos, isclose
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def real_expect(v, op):
    return float(np.vdot(v,op@v).real)


def analyze_support(cfg, dim, rotates):
    mu, nu, kap=cfg["reduced_mass"],cfg["relative_support_frequency"],cfg["rotation_per_displacement"]
    n=cfg["frozen_mobile_particle_count"]
    diag_a, diag_b=cfg["g"]*n,cfg["delta"]
    mid=(diag_a+diag_b)/2
    hx,hz=-cfg["t"],(diag_a-diag_b)/2
    h=sqrt(hx*hx+hz*hz)
    si=np.eye(2)
    sx=np.array([[0.,1.],[1.,0.]])
    sz=np.diag([1.,-1.])
    parallel=hx*sx+hz*sz
    perpendicular=hz*sx-hx*sz
    identity=np.eye(dim)
    lower=np.diag(np.sqrt(np.arange(1,dim)),1)
    x=(lower+lower.T)/sqrt(2*mu*nu)
    p=1j*sqrt(mu*nu/2)*(lower.T-lower)
    osc=np.kron(nu*np.diag(np.arange(dim)+.5),si)
    xop,pop=np.kron(x,si),np.kron(p,si)
    d,v=np.linalg.eigh(x)
    k=kap if rotates else 0.
    c=(v*np.cos(k*d))@v.T
    s=(v*np.sin(k*d))@v.T
    coupling=np.kron(c,parallel)+np.kron(s,perpendicular)+mid*np.eye(2*dim)
    system=osc+coupling
    interaction_force=k*(np.kron(s,parallel)-np.kron(c,perpendicular))
    # At clamped X=0 these two states have the same H_n energy distributions.
    _, spin=np.linalg.eigh(-perpendicular/h)
    eig,basis=np.linalg.eigh(system)
    states={}
    for j,sign in enumerate((-1,1)):
        start=np.kron(identity[0],spin[:,j])
        assert abs(real_expect(start,system)-(mid+nu/2)) < 1e-11
        initial_force=sign*k*h*exp(-k*k/(4*mu*nu))
        assert abs(real_expect(start,interaction_force)-initial_force)<2e-12
        rows=[]
        for time in cfg["times"]:
            evolved=basis@(np.exp(-1j*(eig-eig[0])*time)*(basis.T@start))
            mechanical=real_expect(evolved,osc)-real_expect(start,osc)
            internal=real_expect(evolved,coupling)-real_expect(start,coupling)
            assert abs(mechanical+internal)<2e-12
            # This prediction uses the uncoupled spin at first order in the mechanical coupling.
            applied=sign*k*h
            gap=2*h
            weak_x=applied*(cos(gap*time)-cos(nu*time))/(mu*(nu**2-gap**2))
            weak_p=applied*(nu*sin(nu*time)-gap*sin(gap*time))/(nu**2-gap**2)
            rows.append({"time":time,"relative_X":real_expect(evolved,xop),
                         "relative_P":real_expect(evolved,pop),
                         "partner_force":real_expect(evolved,interaction_force),
                         "delta_oscillator_energy":mechanical,"delta_partner_coupled_energy":internal,
                         "weak_coupling_X":weak_x,"weak_coupling_P":weak_p})
        states[str(sign)]={"initial_force_exact":initial_force,
                           "total_initial_energy":real_expect(start,system),"time_trace":rows}
    for a,b in zip(states["-1"]["time_trace"],states["1"]["time_trace"]):
        assert abs(a["relative_P"]+b["relative_P"])<1e-11
        assert abs(a["relative_X"]+b["relative_X"])<1e-11
    return states


def chemistry(cfg):
    cap=cfg["site_capacity"]
    levels=[]
    for n in range(cap+1):
        a,b=cfg["g"]*n,cfg["delta"]
        levels.append((a+b-sqrt((a-b)**2+4*cfg["t"]**2))/2)
    reports={}
    for cost in cfg["fabrication_energy_per_site_examples"]:
        fixed={}
        for S,Q in cfg["chemical_vertices_S_Q"]:
            energies=[(sum(levels[n] for n in occ)+S*cost,occ)
                      for occ in product(range(cap+1),repeat=S) if sum(occ)==Q]
            E,ns=min(energies)
            fixed[S,Q]=[E,list(ns)]
        e=lambda S,Q:fixed[S,Q][0]
        sequence=[e(2,5)-e(2,4),e(2,6)-e(2,5),e(3,6)-e(2,6)]
        total=e(3,6)-e(2,4)
        assert isclose(sum(sequence),total,rel_tol=1e-12)
        reports[str(cost)]={"vertices":{f"{S} sites, {Q} particles":r for (S,Q),r in fixed.items()},
                            "inserting_one_site_at_fixed_Q4":e(3,4)-e(2,4),
                            "two_particle_additions_then_one_site_addition":sequence,
                            "fixed_mean_density_Q_over_S_2_total_energy_change":total}
    return {"single_site_lower_energies":levels,"bookkeeping":reports}


def calculate(cfg):
    rigid=analyze_support(cfg,cfg["fock_cutoffs"][0],False)
    a,b=[analyze_support(cfg,d,True) for d in cfg["fock_cutoffs"]]
    keys=("relative_X","relative_P","delta_oscillator_energy")
    err=max(abs(u[k]-v[k]) for u,v in zip(a["1"]["time_trace"],b["1"]["time_trace"]) for k in keys)
    assert err<1e-10
    return {"rigid":rigid,"physical_rotation":b,"cutoff_change_max_X_P_mechanical_energy":err,
            "site_insertion":chemistry(cfg)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=1e-8,abs_tol=1e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    result=calculate(cfg)
    dest=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS equal spectra and energy populations, opposite closed-box recoil, site chemical costs")
