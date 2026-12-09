"""Flux, finite local holonomies and compact fermion completions for nine phase parameters."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
X=np.array([[0,1],[1,0]],dtype=complex)
Y=np.array([[0,-1j],[1j,0]],dtype=complex)
Z=np.diag([1.,-1.])
I=np.eye(2)


def kron(items):
    out=np.array([[1.]])
    for item in items:
        out=np.kron(out,item)
    return out


def matrices():
    gamma=[]
    for j in range(4):
        for p in (X,Y):
            gamma.append(kron([Z]*j+[p]+[I]*(3-j)))
    gamma.append(kron([Z]*4))
    eye=np.eye(16)
    for j,g in enumerate(gamma):
        for k,h in enumerate(gamma):
            assert np.allclose(g@h+h@g,2*eye*int(j==k))
    return gamma


def product(mats):
    out=np.eye(mats[0].shape[0],dtype=complex)
    for mat in mats:
        out=out@mat
    return out


def local(gam):
    eye=np.eye(16)
    orientation=np.trace(product(gam)).real/16
    north=(eye-gam[-1])/2
    density=math.factorial(8)/2**8*np.trace(north@product(gam[:8])).real
    area=2*math.pi**4.5/math.gamma(4.5)
    charge=float(density*area/(math.factorial(4)*(2*math.pi)**4))
    assert abs(charge+orientation)<1e-13
    loops=[]
    odd=[]
    for i in range(0,8,2):
        walk=[gam[8],gam[i],gam[i+1],gam[8]]
        U=eye.copy()
        for before,after in zip(walk,walk[1:]):
            # Arcs are quarter great circles. This is the exact Kato parallel transporter.
            step=(eye+after@before)/math.sqrt(2)
            assert np.max(abs(step@before@step.conj().T-after))<1e-13
            U=step@U
        assert np.max(abs(U@north-north@U))<1e-13
        loops.append(float(np.trace(north@U).real/8))
        odd.append((U-U.conj().T)/(2j))
    signed=float(np.trace(north@product(odd)).real/8)
    assert abs(signed+orientation/4)<1e-13
    return {"Clifford_orientation":int(round(orientation)),
            "negative_rank":int(round(np.trace(north).real)),"north_trace_density":float(density),
            "integrated_ch4":charge,"c4_on_small_sphere":-6*charge,
            "individual_normalized_real_traces":loops,"four_loop_signed_trace":signed}


def compact_models(cfg,gam):
    spec=importlib.util.spec_from_file_location("bosonic3334",HERE/cfg["prior_bosonic"])
    prev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prev)
    full=[np.kron(Z,g) for g in gam]
    mass_matrix=np.kron(X,np.eye(16))
    rho=cfg["wilson_coefficient"]
    a=cfg["a"]
    hop=cfg["hopping"]
    rows=[]
    for sample in cfg["angular_probes"]:
        theta=np.zeros(9)
        theta[:len(sample["active"])]=sample["active"]
        sine=np.sin(theta)
        w=2*np.sin(theta/2)**2
        target=2*sum(w)/a**2
        bare=prev.curvature(lambda y: prev.finite_bridge(theta/a,y,a,hop)[0],.007)
        assert abs(4*bare/(hop*a**4)-target)<2e-8
        two=sine.copy()
        two[-1]+=sum(w[:-1])
        H16=sum(q*g/a for q,g in zip(two,gam))
        H32=(sum(q*g for q,g in zip(sine,full))+rho*sum(w)*mass_matrix)/a
        e16=np.linalg.eigvalsh(H16)
        e32=np.linalg.eigvalsh(H32)
        assert max(abs(e16**2-(two@two)/a**2))<1e-12
        assert max(abs(e32**2-target-((rho*sum(w))**2-w@w)/a**2))<1e-12
        rows.append({"label":sample["label"],"theta":theta.tolist(),"bosonic_shape_squared":target,
                     "bosonic_recovered_from_ring":4*bare/(hop*a**4),
                     "sixteen_two_node_energy_squared":float(e16[-1]**2),
                     "thirtytwo_Wilson_energy_squared":float(e32[-1]**2)})
    return rows


def compute(cfg):
    gam=matrices()
    cone=[local(gam),local([-g for g in gam])]
    nodes=[]
    cover_bins=[0]*10
    for corner in itertools.product((0,1),repeat=9):
        k=sum(corner)
        cover_bins[k]+=1
        if not any(corner[:8]):
            nodes.append({"theta9_in_pi":corner[8],"degree":(-1)**corner[8],
                          "ch4_negative":-(-1)**corner[8]})
    assert sum(n["ch4_negative"] for n in nodes)==0
    assert sum(cover_bins[::2])==sum(cover_bins[1::2])==256
    return {"local_linear_cones":cone,"angular_probes":compact_models(cfg,gam),
            "rank16_two_nodes":nodes,"full_four_pi_cover_corner_counts_by_k":cover_bins,
            "four_pi_cover_negative_and_positive_counts":[256,256],
            "local_loop_energy_gap":2*cfg["local_probe_radius"]/cfg["a"]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=5e-8,abs_tol=3e-9)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(path.read_bytes()))
        print("3335 Chern flux, two-node and Wilson spectra, finite Berry transport verified")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
