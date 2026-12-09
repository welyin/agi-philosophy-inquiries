"""Symmetric tensor gauge symbols, rigid charge translations and readout choices."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def cross_matrix(k):
    x,y,z=k
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def symmetric_basis():
    mats=[]
    for i in range(3):
        for j in range(i,3):
            m=np.zeros((3,3))
            m[i,j]=m[j,i]=1. if i==j else 1/math.sqrt(2)
            mats.append(m)
    return np.array(mats)


def magnetic(a, k, tracefree):
    cross=cross_matrix(k)
    double=cross @ a @ cross.T
    if not tracefree:
        return double
    return cross @ (double-np.eye(3)*np.trace(double)/2)


def gauge_test(direction, magnitude, tracefree):
    k=np.array(direction,dtype=float)
    k*=magnitude/np.linalg.norm(k)
    basis=symmetric_basis()
    constraint=np.stack([a@k for a in basis],axis=1)
    if tracefree:
        constraint=np.vstack((constraint,np.trace(basis,axis1=1,axis2=2)))
    rank=int(np.linalg.matrix_rank(constraint))
    null=np.linalg.svd(constraint,full_matrices=True)[2][rank:]
    symbol=np.stack([magnetic(a,k,tracefree).ravel() for a in basis],axis=1)
    for gauge in constraint:
        # In the orthonormal symmetric basis these are the constraint-generated shifts.
        assert np.linalg.norm(symbol@gauge) < 2e-12
    for a in basis:
        b=magnetic(a,k,tracefree)
        np.testing.assert_allclose(b,b.T,atol=2e-12)
        np.testing.assert_allclose(b@k,0,atol=2e-12)
        if tracefree:
            assert abs(np.trace(b)) < 2e-12
    freq=np.linalg.svd(symbol@null.T,compute_uv=False)
    return {"first_class_constraints":rank,"physical_canonical_pairs":len(null),
            "mode_frequencies":np.round(freq,10).tolist(),
            "max_magnetic_response_to_trace_shift":round(float(np.linalg.norm(magnetic(np.eye(3),k,tracefree))),10)}


def moments(positions, charges):
    r=np.asarray(positions,dtype=float)
    q=np.asarray(charges,dtype=float)
    dot=np.sum(r*q,axis=1)
    Q=np.sum(q,axis=0)
    L=np.cross(r,q).sum(axis=0)
    D=dot.sum()
    K=(2*r*dot[:,None]-q*np.sum(r*r,axis=1)[:,None]).sum(axis=0)
    return Q,L,D,K


def run(cfg):
    ratio=cfg["wave_number_ratio"]
    wave={}
    for name,tf,power in (("traceful",False,2),("traceless",True,3)):
        one=gauge_test(cfg["test_vectors"][0],1,tf)
        two=gauge_test(cfg["test_vectors"][0],ratio,tf)
        for direction in cfg["test_vectors"][1:]:
            assert gauge_test(direction,1,tf)==one
            assert gauge_test(direction,ratio,tf)==two
        assert one["physical_canonical_pairs"]==(2 if tf else 3)
        assert all(w==ratio**power for w in two["mode_frequencies"])
        wave[name]={"k1":one,"k2":two,"group_speed_ratio":ratio**(power-1)}
    load=cfg["loads"]
    p=np.array(load["p"])
    a=np.array(load["trial_displacement"])
    pairs={}
    for tag in ("d_parallel","d_orthogonal","d_oblique"):
        d=np.array(load[tag])
        r=np.array([d/2,-d/2])
        q=np.array([p,-p])
        Q,L,D,K=moments(r,q)
        translated=moments(r+a,q)
        matrix=2*(D*np.eye(3)-cross_matrix(L))
        np.testing.assert_allclose(translated[3]-K,matrix@a)
        assert np.allclose(Q,[0,0,0])
        dimension=3-int(np.linalg.matrix_rank(matrix))
        assert dimension==(1 if tag=="d_orthogonal" else 0)
        pairs[tag]={"special_moment_change":(matrix@a).tolist(),"allowed_translation_dimension_by_moments":dimension}
    square=np.array([[.5,0,0],[-.5,0,0],[0,.5,0],[0,-.5,0]])
    charges=np.array([[1,0,0],[-1,0,0],[0,-1,0],[0,1,0]])
    for v,w in zip(moments(square,charges),moments(square+a,charges),strict=True):
        np.testing.assert_allclose(v,w)
    clock=cfg["clock"]
    mode=np.asarray(clock["tensor_mode_A"])
    isotropic=np.diag(clock["isotropic_analyzer_diagonal"])
    axis=np.diag([1,0,0])
    readings={"isotropic":[], "oriented_x":[]}
    for coupling in clock["couplings"]:
        readings["isotropic"].append(float(coupling*np.sum(mode*isotropic)))
        readings["oriented_x"].append(float(coupling*np.sum(mode*axis)))
    assert readings["isotropic"]==[0.,0.,0.]
    orbits=json.loads((HERE/cfg["sources"]["orbital_calibration"]).read_text(encoding="utf8"))
    _, radius_km, period_days, eccentricity=orbits["moons"][0]
    return {"round":3061,"wave_symbols":wave,"traceless_rigid_neutral_pairs":pairs,
            "neutral_four_charge_moments_allow_any_translation":True,
            "clock_energy_shifts_model_units":readings,
            "circular_Io_illustration":{"r_km":radius_km,"quarter_period_days":period_days/4,
             "tabulated_eccentricity":eccentricity,
             "required_abs_angular_moment_compensation_km_per_unit_q":radius_km,
             "required_abs_dilatation_compensation_km_per_unit_q":radius_km},
            "new_cognitive_axioms":0,"matter_clock_coupling_selected":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if verify:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Frozen 3061 results differ.")
        print("3061 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
