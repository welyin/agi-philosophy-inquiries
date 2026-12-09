"""Dirichlet sine-DVR mechanical drive, exact axis potentials and finite-size controls."""
import argparse
import json
from math import isclose, pi
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def prepare(cfg,n):
    p=read(cfg["ring_parameters"])
    raw=np.diag(p["real_bonds"][:3],-1)
    raw[0,-1]=p["real_bonds"][-1]
    ring=np.diag(p["onsite"])-raw-raw.T
    force=np.zeros((4,4))
    force[2,1]=force[1,2]=-p["edge_slope"]
    e,u=np.linalg.eigh(ring)
    w=probabilities(e,cfg["betas"][0])
    f0=w @ np.diag(u.T @ force @ u)
    length=2*cfg["half_box"]
    k=np.arange(1,n+1)
    x=-length/2+length*k/(n+1)
    s=np.sqrt(2/(n+1))*np.sin(pi*np.outer(k,k)/(n+1))
    kinetic=(s*((pi*k/length)**2/(2*cfg["inner_mass"]))) @ s.T
    kc=cfg["coupling_spring"]
    v=(cfg["inner_spring"]+kc)*x*x/2+f0*x
    h0=np.kron(kinetic+np.diag(v),np.eye(4))+np.kron(np.eye(n),ring)-np.kron(np.diag(x),force)
    return np.repeat(x,4),h0


def probabilities(energies,beta):
    p=np.exp(-beta*(energies-energies[0]))
    return p/p.sum()


def readout(q, probability, y, cfg):
    m,ms=cfg["inner_mass"],cfg["surface_mass"]
    a=cfg["inner_radius"]+q
    r=cfg["surface_radius"]+y
    moment=2*(ms*r*r+m*probability @ a**2)
    potentials={}
    for d in cfg["probe_radii"]:
        at=lambda z: 1/(d-z)+1/(d+z)
        surface=ms*at(r)
        pair=m*probability @ at(a)
        b=cfg["alternative_inner_marker_half_separation"]
        split=m*probability @ ((at(a-b)+at(a+b))/2)
        potentials[str(d)]={"center_markers": surface+pair,"split_inner": surface+split}
    return {"interior_mean": float(probability@q), "axis_quadrupole": float(moment),
            "static_or_endpoint_actuator_force": float(2*((cfg["surface_spring"]+cfg["coupling_spring"])*y
                                                         -cfg["coupling_spring"]*(probability@q))),
            "axis_potential_over_G": potentials}


def diff(after,before):
    if isinstance(after,dict):
        return {k:diff(a,before[k]) for k,a in after.items()}
    return float(after-before)


def ramp(q,h,e,u,p,amplitude,T,steps,cfg):
    dt=T/steps
    keep=p>1e-15
    initial_weights=p[keep]/sum(p[keep])
    psi=(u[:,keep]*np.sqrt(initial_weights))*np.exp(-.5j*dt*e[keep])
    full=(u*np.exp(-1j*dt*e))@u.T
    half=(u*np.exp(-.5j*dt*e))@u.T
    smooth=lambda v: amplitude*v**3*(10-15*v+6*v*v)
    kc=cfg["coupling_spring"]
    stiffness=cfg["surface_spring"]+kc
    actuator_work=0.
    for i in range(steps):
        mid=smooth((i+0.5)/steps)
        dy=smooth((i+1)/steps)-smooth(i/steps)
        prob=np.sum(abs(psi)**2,axis=1)
        actuator_work+=2*(stiffness*mid-kc*(prob@q))*dy
        psi *= np.exp(1j*dt*kc*mid*q)[:,None]
        psi=(half if i+1==steps else full)@psi
    prob=np.sum(abs(psi)**2,axis=1)
    final_energy=np.sum(e[:,None]*abs(u.T@psi)**2)-kc*amplitude*(prob@q)+stiffness*amplitude**2/2
    work=2*(final_energy-initial_weights@e[keep])
    assert abs(work-actuator_work)<1.e-6
    return readout(q,prob,amplitude,cfg), float(work)


def values(v):
    if isinstance(v,dict):
        for x in v.values():
            yield from values(x)
    else:
        yield v


def calculate():
    cfg=read("independent_inputs.json")
    beta,other=cfg["betas"]
    amplitude=cfg["surface_excursion"]
    grids=[]
    for n in cfg["sine_grid_sizes"]:
        q,h=prepare(cfg,n)
        e,u=np.linalg.eigh(h)
        p=probabilities(e,beta)
        base=readout(q,(u*u)@p,0.,cfg)
        heat=readout(q,(u*u)@probabilities(e,other),0.,cfg)
        final_e,final_u=np.linalg.eigh(h-np.diag(cfg["coupling_spring"]*amplitude*q))
        fr=readout(q,(final_u*final_u)@p,amplitude,cfg)
        iso=readout(q,(final_u*final_u)@probabilities(final_e,beta),amplitude,cfg)
        data={"cooling_at_fixed_surface": diff(heat,base),
              "isolated_slow_extension": diff(fr,base),"isothermal_slow_extension": diff(iso,base)}
        grids.append(data)
    assert max(abs(v) for v in values(diff(grids[0],grids[1])))<3e-6
    dynamics={}
    for T in cfg["smooth_ramp_durations"]:
        rows=[]
        for steps in cfg["time_steps"]:
            motion,work=ramp(q,h,e,u,p,amplitude,T,steps,cfg)
            rows.append({"change":diff(motion,base),"total_actuator_work":work})
        assert max(abs(v) for v in values(diff(rows[0],rows[1])))<0.0001
        dynamics[str(T)]=rows[-1]
    return {"static_changes":grids[-1],"finite_ramps":dynamics}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    return isclose(a,b,rel_tol=3e-7,abs_tol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert same(result,read("independent_results.json"))
        print("3291 finite mirror apparatus, finite ramp work, thermal loading and exterior potentials verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
