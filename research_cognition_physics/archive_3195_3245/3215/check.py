"""Mechanical, thermal and full finite-time tests on one original five-source box."""
import argparse
from itertools import combinations
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
SETTINGS=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def read(key):
    return json.loads((HERE/SETTINGS[key]).read_text(encoding="utf-8"))


GRAPH=runpy.run_path(str(HERE.parent/"3199"/"check.py"))
MATERIAL=read("physical_material")
SPRING=read("old_spring_measurement")
MOTION=read("mobile_odd_material")
_,COORD,EDGES,_=GRAPH["graph"](MATERIAL["conventional_box"])
LINKS=np.asarray(EDGES)
G=MOTION["g_over_Jzz"]
T=MOTION["t_over_Jzz"]
K=np.r_[np.full(len(COORD),SETTINGS["K_site"]),np.full(len(EDGES),SETTINGS["K_edge"])]


def state_tables():
    f=SETTINGS["force_change_per_Q_squared"]
    h=SETTINGS["force_change_per_neutral_occupation"]
    mu=SETTINGS["edge_force_change_per_Q_squared"]
    a=SPRING["onsite_quadratic"]/SPRING["denominator"]
    assert np.allclose([f*f/(2*K[0]),mu*mu/K[-1]],
                       [SPRING["site_relaxation"]/SPRING["denominator"],SPRING["bond_cross_relaxation"]/SPRING["denominator"]])
    pairs=read("actual_arrow_hops")["short_core_transfer_3_to_24"]
    neutral_rail=MOTION["heldout_neutral_path"]
    qlist=[]
    forces=[]
    energies=[]
    factors=[]
    for mask in range(8):
        bits=list(map(int,MATERIAL["expected_final_bits_in_edge_order"]))
        for i,(u,v) in enumerate(pairs):
            if mask>>i&1:
                assert (bits[u],bits[v])==(1,0)
                bits[u],bits[v]=bits[v],bits[u]
        q=np.array(GRAPH["charges"](bits,EDGES,len(COORD)))
        qlist.append(q)
        z=q*q
        c=z[LINKS[:,0]]@z[LINKS[:,1]]
        factors.append([int(sum(z)),int(z@z),int(c)])
        for site in neutral_rail:
            n=np.zeros(len(COORD))
            n[SETTINGS["fixed_odd_endpoints"]+[site]]=1
            force=np.r_[f*z+h*n,mu*(z[LINKS[:,0]]+z[LINKS[:,1]])]
            forces.append(force)
            energies.append(a*np.sum(z)-(force/K)@force/2)
    return qlist,factors,np.array(forces),np.array(energies)


def hopping():
    # Single mobile neutral on open rail; fixed spectators introduce removable
    # ordering signs. A port phase choice gives positive bonds throughout the rail.
    H=np.zeros((24,24))
    for x in range(24):
        m,i=divmod(x,3)
        for k in range(3):
            H[x,3*(m^(1<<k))+i]=G
        if i<2:
            H[x,x+1]=H[x+1,x]=T
    return H


def source_preference(q):
    u=q*q
    eligible=[x for x in range(len(q)) if x!=63]
    coefficient=SETTINGS["force_change_per_Q_squared"]*SETTINGS["force_change_per_neutral_occupation"]/K[0]
    levels=np.bincount([sum(u[x] for x in triple) for triple in combinations(eligible,3)])
    assert levels[-1]==10 and len(levels)==13
    return [{"beta_Jzz":b,"three_negative_probability":round(1/sum(n*math.exp(-b*coefficient*(12-k))
                    for k,n in enumerate(levels)),9)} for b in SETTINGS["canonical_beta_Jzz"]]


def finite_quantum_certificates(forces,energies,V):
    """Dyson bounds without truncating any of the 192 oscillators."""
    distance2=np.sum((forces-forces[0])**2/K,axis=1)
    shake=distance2[-1]/2
    duration=SETTINGS["ground_transfer_time_Jzz_over_hbar"]
    norm_v=3*abs(G)+math.sqrt(2)*abs(T)
    assert np.isclose(np.max(abs(np.linalg.eigvalsh(V))),norm_v)
    # Powers below five cannot reach the final port. On a bipartite material
    # graph the sixth power cannot reach it either. At order five there are 60.
    assert np.allclose([np.linalg.matrix_power(V,n)[-1,0] for n in range(7)],
                       [0,0,0,0,0,60*G**3*T**2,0],rtol=1e-14,atol=1e-25)
    shortest=duration**5*abs(G**3*T**2)/2
    tail=math.exp(norm_v*duration)*(norm_v*duration)**7/math.factorial(7)
    out=[]
    for omega in SETTINGS["finite_quantum_hbar_omega_over_Jzz"]:
        overlap=math.exp(-shake/(2*omega))
        rms=np.sqrt((energies-energies[0]+distance2/2)**2+omega*distance2/2)
        relative_error=duration*max(rms)+tail/shortest
        strict=[max(0,overlap-relative_error)**2,(overlap+relative_error)**2]
        inclusive=[max(0,1-relative_error)**2,(1+relative_error)**2]
        out.append({"hbar_omega_Jzz":omega,"sudden_cloud_amplitude":round(overlap,9),
                    "all_24_max_rms_Jzz":round(max(rms),9),
                    "relative_norm_error_upper":round(relative_error,9),
                    "ground_joint_probability_bounds":[float(f"{r*shortest**2:.9g}") for r in strict],
                    "inclusive_final_material_probability_bounds":[float(f"{r*shortest**2:.9g}") for r in inclusive],
                    "ground_probability_divided_by_shortest_amplitude_squared":[round(r,9) for r in strict]})
    assert out[0]["ground_joint_probability_bounds"][1]<out[1]["ground_joint_probability_bounds"][0]
    return out,shortest**2


def certify_spectral_bound(h,vals,vecs):
    # The 24-state H is exactly integer in units of 0.01. Validate rounded
    # approximate eigenvectors with integer arithmetic, independently of LAPACK's error report.
    denominator=10**12
    matrix=np.rint(100*h).astype(int).astype(object)
    assert np.allclose(np.asarray(matrix,dtype=float)/100,h)
    vectors=np.rint(denominator*vecs).astype(np.int64).astype(object)
    levels=[int(round(denominator*x)) for x in vals]
    residual=denominator*(matrix@vectors)-100*vectors*np.array(levels,dtype=object)
    total=Fraction(0)
    for i in range(len(vals)):
        v=vectors[:,i]
        norm_sq=int(v@v)
        err_sq=int(residual[:,i]@residual[:,i])
        # Residual / column norm < 10^-10 Jzz in exact arithmetic.
        assert norm_sq>0 and err_sq*10**20 < (100*denominator)**2*norm_sq
        total+=Fraction(abs(int(v[0]*v[-1])),norm_sq)
    assert min(b-a for a,b in zip(levels,levels[1:]))>9*denominator//1000
    assert total<Fraction(4031,100000)
    assert (total+24*Fraction(2,10**8))**2<Fraction(1626,10**6)
    return True


def run():
    q,f,forces,energy=state_tables()
    V=hopping()
    h=V+np.diag(energy)
    vals,vecs=np.linalg.eigh(h)
    overlaps=vecs[0]*vecs[-1]
    cap=np.sum(abs(overlaps))**2
    assert np.min(np.diff(vals))>1e-7
    certified=certify_spectral_bound(h,vals,vecs)
    residual=np.linalg.norm(h@vecs-vecs*vals,ord=2)
    total_modes=len(K)
    delta=forces[-1]-forces[0]
    finite,scale=finite_quantum_certificates(forces,energy,V)
    association=SETTINGS["force_change_per_Q_squared"]*SETTINGS["force_change_per_neutral_occupation"]/K[0]
    return {"round":3215,"active_material_states":len(energy),"retained_oscillators":total_modes,
            "active_mobile_rail":MOTION["heldout_neutral_path"],
            "calibrated_association_per_Q_squared":round(association,9),
            "saturated_association":round(4*association,9),"initial_charge_degeneracies_by_abs_Q":
            {str(k):int(np.sum(abs(q[0])==k)) for k in (0,1,2)},
            "frozen_compensation_canonical_probabilities":source_preference(q[0]),
            "ABC_and_all_relaxed_energies_by_arrow_code":[{"arrow_code":x,"ABC":f[x],
              "energies_neutral_at_3_42_24":np.round(energy[3*x:3*x+3],9).tolist()} for x in range(8)],
            "endpoint_energy_offset":round(energy[-1]-energy[0],9),
            "endpoint_force_changes":{str(i):round(delta[i],9) for i in range(total_modes) if abs(delta[i])>1e-8},
            "total_squared_force_change_over_K":round((delta/K)@delta,9),
            "infinite_frequency_material":{
                "initial_final_spectral_overlap_squared":round(cap,12),
                "all_times_upper_rounded_outward":0.001626,"integer_residual_certificate":certified,
                "smallest_eigengap":round(float(np.min(np.diff(vals))),11),
                "eigensystem_residual_below":1e-13 if residual<1e-13 else float(residual),
                "first_doublet_gap":round(vals[1]-vals[0],10),
                "probabilities":[{"time":t,"P_final":float(f"{abs(np.exp(-1j*t*vals)@overlaps)**2:.9g}")}
                                 for t in (10,100)]},
            "finite_time_joint_certificates":finite,"five_hop_bare_probability_scale":float(f"{scale:.10g}")}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=run()
    file=HERE/"results.json"
    if ap.parse_args().check:
        assert data==json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("3215 force, energy, spectral, and finite oscillator tests passed")
