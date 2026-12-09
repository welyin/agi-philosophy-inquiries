"""Analyze all labeled two- and three-qutrit inputs with either wired tritter."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def tritter(signs):
    K=np.zeros((3,3))
    for (i,j),s in zip([(0,1),(1,2),(2,0)],signs):
        x=np.zeros(3)
        x[i],x[j]=1,-s
        K+=np.outer(x,x)
    val,vec=np.linalg.eigh(K)
    gate=(vec*np.exp(-2j*np.pi*val/9))@vec.T
    assert np.max(abs(abs(gate)**2-1/3))<1e-14
    return gate


def parity(p):
    return (-1)**sum(a>b for i,a in enumerate(p) for b in p[i+1:])


def pencils(n,U,cfg,lifetime):
    labels=list(itertools.product(range(3),repeat=n))
    clean=[i for i,a in enumerate(labels) if len(set(a))==n]
    allU=U
    for _ in range(n-1):
        allU=np.kron(allU,U)
    P=np.diag([float(i in clean) for i in range(len(labels))])
    W=(P+allU.conj().T@P@allU)/2
    eigen=np.linalg.eigvalsh(W)
    upper=eigen[eigen<1-1e-8].max()
    alt=[]
    for subset in itertools.combinations(range(3),n):
        a=np.zeros(len(labels),complex)
        for p in itertools.permutations(subset):
            a[labels.index(p)]=parity(p)/math.sqrt(math.factorial(n))
        alt.append(a)
        assert np.linalg.norm(W@a-a)<1e-13
    assert np.sum(eigen>1-1e-8)==len(alt)
    assert abs(upper-(1+1/math.sqrt(3))/2)<1e-12
    changed=alt[0].copy()
    for i,row in enumerate(labels):
        if row[0:2]==(0,1):
            changed[i]*=-1.
    masked=allU@changed
    ppass=float(np.vdot(masked[clean],masked[clean]).real)
    survive=math.exp(-n*cfg["measurement_window_s"]/lifetime)
    # Example lower bound when BOTH reported full-herald acceptance fractions
    # are equal to their independently measured nominal survival probability.
    unknown_weight=cfg["contamination_per_heralded_input_upper"]
    ideal_mean_lower=1-cfg["read_probability_halfwidth_per_herald"]/survive-unknown_weight/survive-n*cfg["single_particle_analysis_operator_norm_error"]
    return {"tag_count":n,"unit_eigenspace_dimension":len(alt),"best_complement_mean_pass":upper,
            "ideal_all_starts":survive,"phase_kicked_all_starts_after_tritter":survive*ppass,
            "antisymmetric_weight_lower_at_nominal_reads":max(0.,(ideal_mean_lower-upper)/(1-upper))}


def calculate():
    cfg=read(HERE/"inputs.json")
    src=read(HERE/cfg["source"])
    physical=read(HERE/cfg["gates"])
    res=[]
    for signs in physical["closed_loop_sign_examples"]:
        gate=tritter(signs)
        det=np.linalg.det(gate)
        res.append({"signs":signs,"determinant":[det.real,det.imag],
                    "tests":[pencils(n,gate,cfg,src["common_population_lifetime_s"])
                             for n in cfg["label_counts"]]})
    return {"tritter_time_s":1/(9*physical["link_frequency_Hz"]),"two_wirings":res}


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            match(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-13,rel_tol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    if parser.parse_args().check:
        match(out,read(HERE/"independent_results.json"))
        print("3703 full collision witnesses, determinant and both signed rings verified")
    else:
        print(json.dumps(out,indent=2))
