"""Six loaded endpoints versus a separately loaded four-ticket calibration."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results.json"


def previous_program():
    path = HERE.parent/"2537"/"independent_check.py"
    spec=importlib.util.spec_from_file_location("mediator_2537_measurements",path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def four_input(perm):
    iq=np.eye(16)
    j2=sum(perm(4,i,j) for i in range(4) for j in range(i))
    proj=(iq-j2/2)@(iq-j2/6)
    sing=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    original=np.kron(sing,sing).reshape(2,2,2,2).transpose(0,2,1,3).reshape(16)
    assert np.allclose(proj@original,original)
    return original,proj-np.outer(original,original)


def probabilities(weights,gap,g,times,initial,reject_original,perm):
    n=len(weights)
    dim=2**(n+2)
    eye=np.eye(dim)
    bus_tr=(np.eye(4)+perm(2,0,1))/2
    bus=np.kron(np.eye(2**n),bus_tr)
    sect=np.array([i for i in range(dim) if i.bit_count()==(n+2)//2])
    bonds=sum(w*(perm(n+2,i,n)/2-eye/4) for i,w in enumerate(weights))
    energies=[]
    matrices=[]
    for oriented in (1,-1):
        h=bonds+(gap+oriented*g)*bus
        h=h[np.ix_(sect,sect)]
        matrices.append(h)
        energies.append(np.linalg.eigh(h))
    basis0=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    basis1=np.array([0.,1.,1.,0.])/math.sqrt(2)
    seed=np.column_stack([np.kron(initial,b)[sect] for b in (basis0,basis1)])
    def collect(small):
        big=np.zeros((dim,2),complex)
        big[sect]=small
        rows=[]
        for i,old_bus in enumerate((basis0,basis1)):
            output=big[:,i].reshape(2**n,4)
            target=reject_original@output
            k=float(np.linalg.norm(initial@output)**2)
            p=float(np.linalg.norm(target)**2)
            assert np.linalg.norm(target-np.outer(target@old_bus,old_bus)) < 2e-11
            rows.append((p,k,float(np.linalg.norm(output)**2)))
        return np.array(rows)
    data=[]
    for t in times:
        evol=[]
        for es,v in energies:
            evol.append(v@(np.exp(-1j*es*t)[:,None]*(v.T@seed)))
        data.append(collect((evol[0]-evol[1])/2))
    third=(np.linalg.matrix_power(matrices[0],3)-np.linalg.matrix_power(matrices[1],3))@seed/12
    return data,collect(third)[:,0]


def clean(n):
    return 0.0 if abs(n)<5e-25 else float(f"{n:.9g}")


def report():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    stock=json.loads((HERE/cfg["stock_results"]).read_text(encoding="utf-8"))
    pi,pf=map(Fraction,stock["stock_priors"])
    assert pi/pf==256
    older=previous_program()
    cal,read4=four_input(older.perm_matrix)
    original,read6=older.initial_and_screen()
    a,b,c=cfg["activity_A"],cfg["activity_B"],cfg["spectator_common"]
    delta,g=cfg["bus_gap"],cfg["exchange_g"]
    fr=cfg["bus_singlet_probability"]
    wt=np.array([fr,1-fr])
    times=[*cfg["scaled_dwell"],cfg["short_test_t"]]
    six,third=probabilities([a,c,c,b,c,c],delta,g,times,original,read6,older.perm_matrix)
    four,_=probabilities([a,b,c,c],delta,g,times,cal,read4,older.perm_matrix)
    results=[]
    for t,s,f in zip(times,six,four):
        target=s[:,0]/5
        predicted=32*f[:,0]/135
        assert np.max(abs(target-predicted))<1e-12
        data={"t":t,"six_given_i_without_stock_singlet_triplet":[clean(x) for x in target],
              "four_heat_rate_given_i":clean(wt@f[:,2]),
              "four_heat_with_J0_given_i":clean(wt@(f[:,0]+f[:,1])),
              "four_heat_and_original_return_given_i":clean(wt@f[:,1]),
              "overall_forward_from_separately_loaded_four":clean(float(pi)*(wt@predicted)),
              "overall_forward_actual_six":clean(float(pi)*(wt@target)),
              "overall_backward_actual_six":clean(float(pf)*(wt@target))}
        results.append(data)
    u,v=np.array([a,c,c]),np.array([b,c,c])
    c0=g*g*np.sum((u-u.mean())**2)*np.sum((v-v.mean())**2)/1440
    coeff=np.array([c0,c0*64/9])
    assert np.allclose(third/5,coeff,rtol=1e-10,atol=1e-12)
    assert np.allclose(six[-1][:,0]/(5*times[-1]**6),coeff,rtol=.0015)
    flat,_=probabilities([c]*6,delta,g,[.75],original,read6,older.perm_matrix)
    unloaded,_=probabilities([c,c,0,0],delta,g,[.75],cal,read4,older.perm_matrix)
    correct,_=probabilities([c]*4,delta,g,[.75],cal,read4,older.perm_matrix)
    assert np.max(flat[0][:,0])<1e-24 and np.max(correct[0][:,0])<1e-24
    false_prediction=float(pi)*32/135*(wt@unloaded[0][:,0])
    assert false_prediction>1e-10
    return {"round":2539,"source_word_priors":[str(pi),str(pf)],
            "matching_spectator_runs":results,
            "signed_heat_and_delivery_short_t6_excluding_word_prior":[clean(x) for x in coeff],
            "third_matrix_derivative_ratio_triplet_over_singlet":clean(third[1]/third[0]),
            "flat_six_and_unloaded_four":{"t":.75,"six_forward_and_goal":0,
                "properly_loaded_four_prediction":0,
                "false_forward_prediction_from_unloaded_four":clean(false_prediction)}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    data=json.dumps(report(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    if check:
        if OUT.read_text(encoding="utf-8")!=data:
            raise SystemExit("2539 data mismatch")
    else:
        OUT.write_text(data,encoding="utf-8")
    print("2539 main",hashlib.sha256(data.encode()).hexdigest()[:12])

