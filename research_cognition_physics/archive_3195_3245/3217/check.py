"""Two genuine background changes on the original 3--24 transport apparatus."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
INP=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=runpy.run_path(str(HERE.parent/"3210"/"check.py"))
BASE=runpy.run_path(str(HERE.parent/"3215"/"check.py"))
E=np.asarray(OLD["EDGES"])
START=OLD["START"]
CTRL=OLD["INP"]["short_core_transfer_3_to_24"]
MASK=runpy.run_path(str(HERE.parent/"3214"/"check.py"))["COMMON_SPECTATOR"]
OMEGA=INP["dimensionless_hbar_omega"]
COEF=BASE["SETTINGS"]
FS=COEF["force_change_per_Q_squared"]
FE=COEF["edge_force_change_per_Q_squared"]
RAIL=BASE["MOTION"]["heldout_neutral_path"]
FIXED=COEF["fixed_odd_endpoints"]
V=BASE["hopping"]()


def static(bits,position,domain=1):
    q=np.asarray(OLD["charge"](bits))
    n=np.zeros(len(q),int)
    n[FIXED+[position]]=1
    source=domain*q-n
    force=np.r_[FS*source,FE*(source[E[:,0]]+source[E[:,1]])]
    energy=.5*(q@q)-.5*(force@force)
    return q,source,force,energy


def reflect(index):
    mask,k=divmod(index,3)
    d,b,c=(mask>>j&1 for j in range(3))
    return 3*((1-d)+2*(1-c)+4*(1-b))+2-k


def prepare(route):
    state=START
    energies=[static(START,3)[-1]]
    active={h for pair in CTRL for h in pair}
    for u,v in route:
        assert E[u,0]==E[v,0] and not ({u,v}&active)
        assert (MASK>>u&1)==(MASK>>v&1)==0
        state=OLD["swap"](state,[(u,v)])
        assert state is not None
        energies.append(static(state,3)[-1])
    return state,energies


def neutral_loading(q):
    # Exact hundredths of Jzz, apart from an input-independent constant for
    # fixed particle number. Site 63 keeps the fourth, compensating fermion.
    nb=OLD["NB"]
    sites=tuple(range(63))
    cost={v:20*int(q[v])+sum(int(q[w])-int(w==63) for w in nb[v]) for v in sites}
    counts={}
    arrangements={}
    for triple in combinations(sites,3):
        val=sum(cost[i] for i in triple)-sum(j in nb[i] for i,j in combinations(triple,2))
        counts[val]=counts.get(val,0)+1
        arrangements[val]=triple
    low,next_low=sorted(counts)[:2]
    assert counts[low]==1 and arrangements[low]==(3,6,34)
    return {"number_of_triples":sum(counts.values()),"unique_ground_sites":list(arrangements[low]),
            "stationary_excitation_gap_Jzz":(next_low-low)/100}


def material(route):
    seed,cost=prepare(route)
    q0,s0,_,initial=static(seed,3)
    neighbors=[sum(s0[v] for v in OLD["NB"][center]) for center in (3,24)]
    forces=[]
    energies=[]
    for k in range(8):
        bits=OLD["swap"](seed,[pair for j,pair in enumerate(CTRL) if k>>j&1])
        assert bits is not None
        for pos in RAIL:
            q,source,force,energy=static(bits,pos)
            assert np.array_equal(q,np.asarray(OLD["charge"](bits^MASK)))
            forces.append(force)
            energies.append(energy)
    forces=np.asarray(forces)
    energy=np.asarray(energies)
    delta_sq=np.sum((forces[:,None,:]-forces[None,:,:])**2,axis=2)
    overlap=np.exp(-delta_sq/(4*OMEGA))
    HP=np.diag(energy)+V*overlap
    reflect_ids=[reflect(i) for i in range(24)]
    assert np.allclose(delta_sq,delta_sq[np.ix_(reflect_ids,reflect_ids)])
    is_mirror=np.allclose(HP,HP[np.ix_(reflect_ids,reflect_ids)],atol=1e-12,rtol=0)
    assert is_mirror==(neighbors[0]==neighbors[1])
    assert abs((energy[-1]-initial)+3*FE**2*(neighbors[0]-neighbors[1]))<1e-12
    vals,U=np.linalg.eigh(HP)
    # One-port Stark/return weights of an initially dressed core. Never use a
    # transfer probability to set the clock or rank the spectral peaks.
    dominant=np.argsort(-abs(U[0])**2)[:2]
    calibration=math.pi/abs(np.diff(vals[dominant])[0])
    hopping_bound=max(sum(abs(V)))
    off_diagonal_bound=max(np.sum(abs(V)*np.sqrt(-np.expm1(-delta_sq/(2*OMEGA))),axis=1))
    gap=OMEGA-(max(energy)-min(energy))-2*hopping_bound
    assert gap>0
    return HP,dict(
        preparation_energy_differences=np.round(np.asarray(cost)-cost[0],8).tolist(),
        positive_nodes=[int(i) for i in np.flatnonzero(q0>0)],
        static_three_mobile_neutral_loading=neutral_loading(q0),
        positive_dimer_neighbors=[[int(v) for v in sorted(OLD["NB"][i]) if q0[v]==1] for i in (0,5)],
        neighbor_source_sums=[int(n) for n in neighbors],
        relaxed_initial_final=np.round([energy[0],energy[-1]],8).tolist(),
        exact_material_mirror=is_mirror,
        squared_source_force_change=float(round(delta_sq[0,-1],9)),
        dominant_initial_component_indices=sorted(int(i) for i in dominant),
        dominant_initial_component_weights=np.round(abs(U[0,dominant])**2,9).tolist(),
        own_initial_port_clock=round(calibration,6),
        gap_bound=round(gap,8),off_diagonal_bound=round(off_diagonal_bound,10)),calibration


def evaluate():
    output={}
    matrices={}
    clocks={}
    for name,route in INP["background_preparations"].items():
        matrices[name],output[name],clocks[name]=material(route)
    time=clocks[INP["calibration"]]
    for key,h in matrices.items():
        val,u=np.linalg.eigh(h)
        overlap=u[0]*u[-1]
        amplitude=abs(np.exp(-1j*(val-val[0])*time)@overlap)
        item=output[key]
        # Coefficients rounded toward a weaker norm bound before forming the certificate.
        beta=item["off_diagonal_bound"]+1e-9
        gap=item["gap_bound"]-1e-7
        error=(2+time*beta)*beta/gap
        item["PHP_all_times_spectral_upper"]=round(float(np.sum(abs(overlap))**2),10)
        item["PHP_joint_probability_common_clock"]=round(float(amplitude**2),9)
        item["full_oscillator_state_norm_error_upper"]=round(error,9)
        item["full_ground_and_material_probability_common_clock"]=[
            round(max(0,amplitude-error)**2,9),round(min(1,amplitude+error)**2,9)]
    assert output["intact_two_dimers"]["positive_dimer_neighbors"]==[[33],[47]]
    assert output["intact_two_dimers"]["full_ground_and_material_probability_common_clock"][0]>.7
    return {"round":3217,"seed_backgrounds":output,
            "dimensionless_hbar_omega":OMEGA,"common_clock_hbar_over_Jzz":round(time,7),
            "isolated_neutral_onsite_cross_per_signed_Q":round(FS**2+4*FE**2,8),
            "neighbor_cross_per_signed_Q":round(FE**2,8),
            "spectator_mask_disjoint_and_same_Q_in_each_history":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    results=evaluate()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf-8"))==results
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print("3217 three physical background, mirror and full finite-frequency checks passed")
