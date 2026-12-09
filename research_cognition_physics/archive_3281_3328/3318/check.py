"""Positive singlet-quintet transitions and two distinct tensor dynamics at fixed static response."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def dispersion(k,jc,kappa,delta,u,detuning):
    d=np.diag(delta)
    root=np.diag(np.sqrt(delta))
    hat2=4*np.sum(np.sin(np.asarray(k)/2)**2)
    exchange=(1-detuning)*jc-kappa*hat2
    stiffness=d-2*exchange*np.outer(u,u)
    w2,v=np.linalg.eigh(root@stiffness@root)
    e,vn=np.linalg.eigh(stiffness)
    assert min(w2)>-2e-14 and min(e)>-2e-14
    if hat2==0 and detuning==0:
        assert max(abs(w2[0]),abs(e[0]))<2e-14
        w2[0]=e[0]=0.0
    residues=[2*root@np.outer(vec,vec)@root for vec in v.T]
    residues_nc=[2*energy*np.outer(vec,vec) for energy,vec in zip(e,vn.T)]
    assert np.allclose(sum(residues),2*d)
    assert np.allclose(sum(residues_nc),2*stiffness)
    if min(e)>1e-10:
        static=sum(R/z for R,z in zip(residues,w2))
        static_nc=sum(R/z**2 for R,z in zip(residues_nc,e))
        assert np.allclose(static,2*np.linalg.inv(stiffness),rtol=3e-10)
        assert np.allclose(static,static_nc,rtol=3e-10)
        # At sub-threshold test frequency compare the normal-mode and susceptibility resummations.
        freq=0.37*np.sqrt(w2[0])
        bare=np.diag(2*delta/(delta**2-freq**2))
        full=bare+exchange*np.outer(bare@u,bare@u)/(1-exchange*(u@bare@u))
        assert np.allclose(full,sum(R/(z-freq**2) for R,z in zip(residues,w2)),rtol=3e-10)
    return {"k":list(k),"hat_k_squared":float(hat2),"J":float(exchange),
            "pair_energies":np.sqrt(np.maximum(w2,0)).tolist(),
            "number_conserving_energies":e.tolist(),
            "pair_soft_residue":residues[0].tolist(),"pair_optical_residue":residues[1].tolist(),
            "hop_soft_residue":residues_nc[0].tolist()}


def inputs_and_stability(delta,u):
    # Independent verifications directly in one positive six-state Hilbert space.
    q=[]
    for a in range(5):
        op=np.zeros((6,6))
        op[0,a+1]=op[a+1,0]=1
        q.append(op)
    parity=np.diag([1]+[-1]*5)
    project_excited=np.diag([0]+[1]*5)
    assert all(np.array_equal(parity@op@parity,-op) for op in q)
    coeff=np.array([.2,.4,-.3,.7,-.1])
    O=np.einsum("a,aij->ij",coeff,q)
    for gap in delta:
        for h in [0,.07,.45,1.0]:
            lowest=np.linalg.eigvalsh(gap*project_excited-h*O)[0]
            expected=(gap-np.sqrt(gap**2+4*h*h*(coeff@coeff)))/2
            assert abs(lowest-expected)<2e-13
    return 1/(2*np.sum(u**2/delta))


def compute(cfg):
    delta=np.array(cfg["gaps"],float)
    u=np.array(cfg["material_weights"],float)
    kap=cfg["exchange_gradient"]
    jc=inputs_and_stability(delta,u)
    a,b,c=(np.sum(u*u/delta**p) for p in [1,2,3])
    vel=math.sqrt(2*kap*a*a/c)
    band_curvature=2*kap*a*a/b
    modes=[dispersion(k,jc,kap,delta,u,0) for k in cfg["dynamic_wavevectors"]]
    detuned=[dispersion([0,0,0],jc,kap,delta,u,t) for t in cfg["detuning_fraction"]]
    checks=[]
    for k in cfg["large_n_approach_momenta"]:
        item=dispersion([k,0,0],jc,kap,delta,u,0)
        checks.append([k,item["pair_energies"][0]/k,item["number_conserving_energies"][0]/k**2])
    assert abs(checks[-1][1]/vel-1)<3e-6 and abs(checks[-1][2]/band_curvature-1)<4e-6
    ports={name:np.array(v) for name,v in cfg["probe_materials"].items()}
    h=(u/delta)/a
    bare=2*np.diag(1/delta)
    local=bare-np.outer(bare@u,bare@u)*jc
    k=np.array(cfg["static_transfer"])
    hat2=4*np.sum(np.sin(k/2)**2)
    nonlocal_kernel=np.outer(h,h)/(kap*hat2)
    record=dispersion(k,jc,kap,delta,u,0)
    soft=np.array(record["pair_soft_residue"])
    rows={}
    for label,port in ports.items():
        first=ports["A"]
        rows[label]={"local_kernel":float(first@local@port),
                     "parallel_separated_exchange":float(-first@nonlocal_kernel@port),
                     "perpendicular_separated_exchange":float(first@nonlocal_kernel@port/2),
                     "parallel_full_Born":float(-first@(local+nonlocal_kernel)@port),
                     "soft_residue_relative_to_AA_at_this_k":float(first@soft@port/(first@soft@first))}
    assert abs(rows["D"]["parallel_separated_exchange"])<1e-12
    assert abs(rows["D"]["parallel_full_Born"])>1e-2
    n1,n2=np.array(cfg["asymptotic_probe_axes"])
    def polar(n):
        return np.sqrt(1.5)*(np.outer(n,n)-np.eye(3)/3)
    assert np.isclose(np.sum(polar(n1)*polar(n2)),-.5)
    return {"Jc":jc,"sound_velocity":vel,"number_conserving_curvature":band_curvature,
        "infrared_material_coupling_vector":h.tolist(),"contact_matrix":local.tolist(),
        "critical_modes":modes,"uniform_modes_for_detuning":detuned,
        "small_momentum_check_k_pair_over_k_hop_over_k2":checks,
        "static_on_shell_probe_scattering":rows,
        "orientation_long_range_ratios_AA_parallel_AB_parallel_AB_orthogonal_AD":[1,.25,-.125,0]}


def matches(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert matches(data,json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: positive local transitions, two dynamical spectra and the common static Born kernel")
