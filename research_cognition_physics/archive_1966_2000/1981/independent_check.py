"""How much of the real thinning bit is present in the old heat pair?"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def old(name):
    return HERE.parent / name


def config(name):
    return json.loads(old(name).read_bytes())


def rounded(value):
    return round(float(value), 10) or 0.


def compute():
    m=config("1980/inputs.json")["masses"]
    def factor(z, key):
        u=4*(m[key]/m["K"])**2/z
        return (1+u/2)*math.sqrt(max(0.,1-u))
    h=factor(.35,"mu")/factor(.35,"e")
    assert factor(.1,"mu")==0
    compose=runpy.run_path(str(old("../archive_1930_1965/1960/check.py")))["compose"]
    gate=compose(config("../archive_1930_1965/1960/inputs.json"))
    rel=np.array([-.5j,math.sqrt(3)/2])
    thermal=np.diag([15,5,6,2])/28
    full=gate@np.kron(np.outer(rel,rel.conj()),thermal)@gate.conj().T
    full=full.reshape(2,4,2,4)
    y0,y1=full[1,:,1,:],full[0,:,0,:]
    d0,d1=y0+(1-h)*y1,h*y1
    stat=d0+d1
    positive=np.diag([0.,1.,0.,1.])
    diag_00=np.diag([1.,0.,0.,0.])
    diag_11=np.diag([0.,0.,0.,1.])
    eigens, columns = np.linalg.eigh((d1-d0)[1:3,1:3])
    assert eigens[0]<0<eigens[1]
    read=[]
    for column in columns.T:
        v=np.r_[0j,column,0j]
        read.append(np.outer(v,v.conj()))
    assert np.real((d1-d0)[0,0])<0 and np.real((d1-d0)[3,3])<0
    zero_guess=diag_00+diag_11+read[0]
    one_guess=read[1]
    def tr(x):
        return float(np.trace(x).real)
    def expectation(obs,rho):
        return tr(obs@rho)
    def record(gate_rho):
        return sum(proj@gate_rho@proj for proj in (zero_guess,one_guess))
    err=expectation(zero_guess,d1)+expectation(one_guess,d0)
    hel=(1-np.linalg.norm(d1-d0,ord="nuc"))/2
    assert abs(err-hel)<1e-12
    a=24*(2*h-1)
    analytic=(17*h+22-math.sqrt((a+20)**2-20*a)/2)/112
    assert abs(analytic-err)<1e-12
    err_local=np.minimum(np.diag(d0).real,np.diag(d1).real).sum()
    no_message=tr(d1)
    assert abs(err_local-no_message)<1e-12
    assert abs(tr(y1)-41/112)<1e-12
    coin_lost=41*(1-h)/112
    first=expectation(positive,stat)
    after=expectation(positive,record(stat))
    z0,z1=y0[1:3,1:3],y1[1:3,1:3]
    overlap=tr(z0@z1)/(tr(z0)*tr(z1))
    assert abs(overlap-.25)<1e-12 and abs(first-41/112)<1e-12
    inferred_b_correlation={}
    for guess,proj in enumerate((zero_guess,one_guess)):
        for f,source in enumerate((d0,d1)):
            inferred_b_correlation[f"guess{guess}_F{f}"]={
                "prob":rounded(expectation(proj,source)),
                "B_high_joint":rounded(expectation(positive,proj@source@proj))}
    post_with_flux_unchanged={}
    for f,source in enumerate((d0,d1)):
        # Each measured one-excitation eigenvector is brought to the same normalized state.
        v=np.array([0,math.sqrt(.75),.5,0],complex)
        reprepared=diag_00@source@diag_00+diag_11@source@diag_11
        reprepared+=np.outer(v,v.conj())*(tr(read[0]@source)+tr(read[1]@source))
        assert abs(expectation(positive,source-reprepared))<1e-12
        post_with_flux_unchanged[str(f)]=rounded(expectation(positive,reprepared))
    unit=config("../archive_1930_1965/1964/results.json")
    transfer={}
    for label, bins in unit["windows"].items():
        transfer[label]={key:rounded((after-first)*spec["one_high_template"][1])
                         for key,spec in bins.items()}
    return {"h0":0.,"h1":rounded(h),"source_single_excitation_weights_over_112":[20,24],
            "source_projector_overlap_squared":rounded(overlap),
            "minimum_XOR_leftover_error":{
                "true_F_copy":0.,"true_Y_only_or_true_Y_and_AB":rounded(coin_lost),
                "AB_coherent_collective":rounded(err),"AB_energy_populations_only":rounded(err_local),
                "AB_no_back_action_with_all_old_partners":rounded(no_message)},
            "B_high_initial":rounded(first),"B_high_Luders":rounded(after),
            "Luders_change_in_B_gap_units":rounded(after-first),
            "arbitrary_feedback_change_in_B_gap_units":[rounded(-33/112),rounded(11/112)],
            "B_high_joint_with_true_F_after_population_restoring_feedback":post_with_flux_unchanged,
            "Luders_decision_with_independent_truth_and_later_B":inferred_b_correlation,
            "boost_window_Luders_minus_no_reader_E_star":transfer,
            "new_energy_gap_assumed":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    body=json.dumps(result,sort_keys=True,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(body,encoding="utf8")
    print("1981 independent",hashlib.sha256(body.encode()).hexdigest()[:12])
