"""Follow the physical Fock and recoil inventory in each cell for two labeled cargoes."""
import argparse
from collections import deque
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def update(register,cell,change):
    out=list(register)
    out[cell]=tuple(a+b for a,b in zip(out[cell],change))
    return tuple(out)


def experiment(cfg,old,module,layout):
    n=cfg["cells"]; hop=cfg["hop"]
    q=2*math.pi*old["mode"]/old["length"]
    p=2*math.pi*old["support_momentum_index"]/old["length"]
    ref=tuple([(4,2,0,-2)]*n)  # n+, n-, auxiliary occupation, support (P-p)/q
    g=np.asarray(old["leg_half_gaps"])/math.sqrt(3)
    def moves(key):
        x,y,a,b,reg=key
        if (a,b)==(0,0):
            for step in (-1,1):
                if 0<=x+step<n: yield (x+step,y,a,b,reg),-hop
                if 0<=y+step<n: yield (x,y+step,a,b,reg),-hop
        if x!=y: return
        nplus,nminus,d,momentum=reg[x]
        for who,leg in enumerate((a,b)):
            if leg in (0,1):
                if layout=="hard" and d==1: continue
                occ=(nplus,nminus)[leg]
                rung=math.sqrt(1+d) if layout=="harmonic" else 1
                direction=1 if leg==0 else -1
                r=update(reg,x,(-int(leg==0),-int(leg==1),1,direction))
                yield (x,y,2 if who==0 else a,2 if who==1 else b,r),g[leg]*math.sqrt(occ)*rung
            else:
                for end in (0,1):
                    occ=(nplus,nminus)[end]
                    rung=math.sqrt(d) if layout=="harmonic" else 1
                    direction=1 if end==0 else -1
                    r=update(reg,x,(int(end==0),int(end==1),-1,-direction))
                    yield (x,y,end if who==0 else a,end if who==1 else b,r),g[end]*math.sqrt(occ+1)*rung
    start=(0,n-1,0,0,ref)
    queue=deque([start]); keys=[start];seen={start}
    while queue:
        node=queue.popleft()
        for nxt,_ in moves(node):
            if nxt not in seen:
                keys.append(nxt);seen.add(nxt);queue.append(nxt)
    lab=np.zeros((len(keys),len(keys)))
    states,local,_,_=module.build(2,layout,old)
    model_keys=[(x,y,0,0) for x,y in itertools.product(range(n),repeat=2)]
    model_keys += [(x,x,a,b) for x in range(n) for a,b in states if (a,b)!=(0,0)]
    order={a:i for i,a in enumerate(model_keys)}
    assert len(keys)==len(model_keys) and len({key[:4] for key in keys})==len(keys)
    omega=old["light_speed"]*q
    P0=p-2*q
    def stored(reg):
        return sum((np_+nm+d)*omega + d*old["excitation_detuning"]+(p+m*q)**2/(2*old["support_mass"])
                   for np_,nm,d,m in reg)
    base=stored(ref)
    for key in keys:
        x,y,a,b,reg=key
        i=order[key[:4]]
        for jcell,(plus,minus,d,m) in enumerate(reg):
            assert plus-minus+m==0 and plus+minus+d==6
            if (a,b)==(0,0) or jcell!=x:
                assert reg[jcell]==ref[jcell]
        lab[i,i]=stored(reg)-base+((a,b).count(1))*old["initial_g2_energy"]
        for nxt,amplitude in moves(key):
            lab[order[nxt[:4]],i]+=amplitude
    assert np.max(abs(lab-lab.T))<1e-14
    # Assemble the single shared-source model in a different order, then compare full operators.
    old_H=np.zeros_like(lab)
    for i,(x,y,a,b) in enumerate(model_keys[:n*n]):
        for to in ((x+1,y,0,0),(x-1,y,0,0),(x,y+1,0,0),(x,y-1,0,0)):
            if to in order: old_H[order[to],i]=-hop
    for x in range(n):
        ix=[order[(x,x,a,b)] for a,b in states]
        old_H[np.ix_(ix,ix)]+=local-local[0,0]*np.eye(len(local))
    residual=float(np.max(abs(lab-old_H)))
    assert residual < 2e-13
    es,w=np.linalg.eigh(lab)
    evolution=(w*np.exp(-1j*cfg["time"]*es))@w.conj().T
    open_indices=list(range(n*n))
    # Initial alternatives carry orthogonal spectator records; report an unnormalized
    # output coherence on the open channel, also valid if the record is later recombined.
    lhs=evolution[open_indices,order[(0,n-1,0,0)]]
    rhs=evolution[open_indices,order[(n-1,0,0,0)]]
    coherence=np.outer(lhs,rhs.conj())
    # A separate pinned exposure isolates the difference between a cargo-only and joint read.
    el,vl=np.linalg.eigh(local)
    out=vl@(np.exp(-1j*cfg["time"]*el)*vl[0].conj())
    g1_prob=float(abs(out[0])**2)
    g2_prob=float(abs(out[states.index((1,1))])**2)
    return {"reachable_joint_dimension":len(keys),"maximum_operator_difference":residual,
            "elastic_block_coherence_trace_norm":float(np.linalg.norm(coherence,ord="nuc")),
            "pinned_two_cell_fringe":{
                "elastic_g1g1_all_launch_probability":g1_prob,
                "double_g2_all_launch_probability":g2_prob,
                "shared_mode_g2_bright_dark":[g2_prob,0.],
                "local_modes_g2_bright_dark":[g2_prob/2,g2_prob/2],
                "local_modes_elastic_bright_dark":[g1_prob,0.]},
            "baseline_photons_per_array":6*n,"support_count":n}


def calculate(cfg):
    spec=importlib.util.spec_from_file_location("old_contact",HERE/cfg["original_joint_model"])
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old=read(cfg["calibration"])
    result = {name: experiment(cfg, old, mod, name) for name in ("hard", "harmonic")}
    sampling_error = math.sqrt(math.log(2 * cfg["checked_events"] / cfg["family_failure"])
                               / (2 * cfg["launches"]))
    halfwidth = cfg["phase_readout_error"] + sampling_error
    for layout in ("hard", "harmonic"):
        fringe = result[layout]["pinned_two_cell_fringe"]
        assert fringe["local_modes_g2_bright_dark"][1] - fringe["shared_mode_g2_bright_dark"][1] > 2 * halfwidth
    result["finite_probability_halfwidth"] = halfwidth
    return result


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):check(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    opt=p.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check",action="store_true");opt.add_argument("--write",action="store_true")
    args=p.parse_args()
    r=calculate(read("inputs.json"))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    else:
        check(r,json.loads(path.read_bytes()))
        print("2945 physical per-cell Fock custody, elastic records and lost bare coherence verified.")
