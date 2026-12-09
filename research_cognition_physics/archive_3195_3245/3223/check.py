"""Conditional transfer and opposite angular recoil on the physical six-link loop."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
MATERIAL = runpy.run_path(str(HERE.parent/"3217/check.py"))
RING = CFG["ring_order"]
G = CFG["bare_hop_over_Jzz"]
OMEGA = CFG["mechanical_hbar_omega_over_Jzz"]
CUT = CFG["rotor_cut"]
ER = 2 * CFG["single_rotor_energy_Jzz_at_one_quantum"]


def endpoint_box(name):
    material = MATERIAL
    old = material["OLD"]
    seed, _ = material["prepare"](material["INP"]["background_preparations"][name])
    seed = old["swap"](seed,[tuple(CFG["preparation_after_registered_background"])])
    mask = sum(1<<edge for edge in RING)
    assert [seed>>e&1 for e in RING] == [0,1]*3
    assert mask & material["MASK"] == 0
    states = [(sum(1<<e for e in c)|(seed & ~mask),v)
              for c in combinations(RING,3) for v in material["RAIL"]]
    lookup = {s:i for i,s in enumerate(states)}
    force, energy = [], []
    for bits, site in states:
        q, _, f, e = material["static"](bits,site)
        assert np.array_equal(q,old["charge"](bits^material["MASK"]))
        force.append(f)
        energy.append(e)
    force, energy = np.asarray(force), np.asarray(energy)
    delta2 = np.sum((force[:,None]-force[None,:])**2,axis=2)
    assert np.allclose(force[lookup[seed,3]],force[lookup[seed^mask,3]])
    bare = np.zeros((len(states),len(states)))
    active = np.diag(energy)
    tag = np.zeros_like(active)
    for i,(bits,v) in enumerate(states):
        for a,b in zip(RING,RING[1:]+RING[:1]):
            if not (bits>>a&1) or (bits>>b&1):
                continue
            j = lookup[bits^(1<<a)^(1<<b),v]
            bare[i,j]=bare[j,i]=G
            value=G*math.exp(-delta2[i,j]/(4*OMEGA))
            if [a,b]==CFG["tagged_directed_swap"]:
                tag[j,i]=value
            else:
                active[i,j]=active[j,i]=value
        k=material["RAIL"].index(v)
        if k+1<len(material["RAIL"]):
            j=lookup[bits,material["RAIL"][k+1]]
            bare[i,j]=bare[j,i]=G
            active[i,j]=active[j,i]=G*math.exp(-delta2[i,j]/(4*OMEGA))
    vnorm=max(np.sum(bare,axis=1))
    beta=max(np.sum(bare*np.sqrt(-np.expm1(-delta2/(2*OMEGA))),axis=1))
    gap=OMEGA-np.ptp(energy)-ER*CUT**2-2*vnorm
    assert gap>0
    return active,tag,lookup[seed,3],lookup[seed^mask,3],beta+1e-12,gap-1e-10


def probabilities(amplitudes, error):
    return {key:{"projected":round(abs(z)**2,12),
                 "full_interval":[max(0,math.floor(1e10*(max(0,abs(z)-error)**2))/1e10),
                                  min(1,math.ceil(1e10*(abs(z)+error)**2)/1e10)]}
            for key,z in amplitudes.items()}


def simulate(name):
    active,tag,src,dst,beta,gap = endpoint_box(name)
    n=len(active)
    momenta=np.arange(-CUT,CUT+1)
    h=np.kron(np.eye(len(momenta)),active)+np.kron(np.diag(ER*momenta**2),np.eye(n))
    shift=np.kron(np.diag(np.ones(len(momenta)-1),-1),tag)
    h+=shift+shift.T
    values,basis=np.linalg.eigh(h)
    rows=np.array([basis[CUT*n+dst]*basis[(CUT+k)*n+src] for k in (0,1)])
    back=basis[(CUT+1)*n+src]*basis[CUT*n+src]
    result=[]
    for clock in CFG["clock_in_inverse_bare_hop"]:
        time=clock/G
        a,b=rows@np.exp(-1j*(values-values[0])*time)
        # Dyson orders lower than CUT cannot leave the finite rotor cutoff.
        tail=2*clock**CUT/math.factorial(CUT)/(1-clock/(CUT+1))
        osc=(2+time*beta)*beta/gap
        error=osc+tail
        p=probabilities({"plus":(a+b)/math.sqrt(2),"minus":(a-b)/math.sqrt(2),
                         "m1_in_opposite_unit_recoil":b,"m0_in_no_recoil":a},error)
        if clock==1:
            assert p["plus"]["full_interval"][0]>p["minus"]["full_interval"][1]
        result.append({"gT_over_hbar":clock,"mechanical_amplitude_error_upper":math.ceil(osc*1e10)/1e10,
                       "rotor_amplitude_error_upper":math.ceil(tail*1e10)/1e10,**p})
    returned=[]
    for clock in CFG["additional_complete_return_times_in_inverse_bare_hop"]:
        # An initial m=0 can exit the cutoff only after at least CUT+1 hops.
        tail=2*clock**(CUT+1)/math.factorial(CUT+1)/(1-clock/(CUT+2))
        error=(2+clock/G*beta)*beta/gap+tail
        z=back@np.exp(-1j*(values-values[0])*clock/G)
        prob=probabilities({"return_and_one_quantum":z},error)
        assert prob["return_and_one_quantum"]["full_interval"][0]>0
        returned.append({"gT_over_hbar":clock,**prob})
    return {"complement_and_phase_comparison":result,"complete_arrow_return_from_m0":returned}


def calculate():
    return {"charge_neutral_configuration_count":60,"projected_dimension":60*(2*CUT+1),
            "relative_rotor_energy_unit_Jzz":ER,"backgrounds":{name:simulate(name) for name in CFG["backgrounds"]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8"))==data
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
