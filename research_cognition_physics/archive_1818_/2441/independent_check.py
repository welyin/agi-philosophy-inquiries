"""Trusted finite calorimetry versus a common classical label, including zero heat."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def rounded(x):
    return round(float(np.real(x)), 10) + 0.


def thermal_effects():
    spec=importlib.util.spec_from_file_location("archived_2440_heat", HERE.parent/"2440"/"independent_check.py")
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    U=prior.thermodynamic_contact(.5)
    bits=prior.counts
    weights=np.prod(np.where(bits,1/3,2/3),axis=1)
    effects=np.zeros((3,2,2),dtype=complex)
    for start in range(8):
        for finish in range(8):
            K=U[2*finish:2*finish+2,2*start:2*start+2]
            delta=bits[finish,1]-bits[start,1]
            effects[delta+1]+=weights[start]*(K.conj().T@K)
    a=np.trace(effects,axis1=1,axis2=2).real/2
    b=np.array([(np.trace(E@prior.history)/2).real for E in effects])
    assert np.allclose(effects, a[:,None,None]*np.eye(2)+b[:,None,None]*prior.history)
    assert np.isclose(sum(a),1) and np.isclose(sum(b),0)
    return a,b


def joint_tables(p, a, b):
    # Basis labels (x,z) for vectors, setting order (Z,X) for both stations.
    r=2*p-1
    v=2*math.sqrt(p*(1-p))
    target=np.zeros((2,2,2,3))
    for k in range(2):
        for i,h in enumerate((-1,1)):
            freq=(1+h*r)/2 if k==0 else .5
            reduced=[h,0.] if k==0 else [r,h*v]
            for l in range(2):
                target[k,l,i,:]=freq*(a+b*reduced[l])
    axis=np.array([[v,1.],[1.,-v]])  # columns correspond to calibrated X, Z.
    assert np.all(a >= abs(b)*np.linalg.norm(axis[0])-1.e-12)
    fake=np.zeros_like(target)
    for z in (-1,1):
        for x in (-1,1):
            w=(1+z*r)/4
            bloch=axis.T@np.array([z,v*x])/(1+v*v)
            assert np.isclose(np.linalg.norm(bloch),1)
            for k,h in enumerate((z,x)):
                for l in range(2):
                    fake[k,l,(h+1)//2]+=w*(a+b*(axis[l]@bloch))
    assert np.allclose(fake,target)
    return v,float(np.max(abs(fake-target)))


def compute():
    a,b=thermal_effects()
    q=b[2]-b[0]
    q0=a[2]-a[0]
    assert abs(q0)<1.e-11 and q>0
    baseline=a[2]+a[0]
    imbalance=b[2]+b[0]
    hmax=baseline+abs(imbalance)
    result=[]
    for p in [.75,(2+math.sqrt(3))/4,(2-math.sqrt(3))/4]:
        v,err=joint_tables(p,a,b)
        classical=q*math.sqrt(1+v*v)
        quantum=q*(1+v*v)
        half_gap=(quantum-classical)/2
        # Per matched setting. Valid for both hypotheses with trusted full effects.
        n=math.ceil(2*(hmax*(1+v*v)+2*half_gap/3)*math.log(100)/half_gap**2)
        iz=baseline+imbalance*(2*p-1)-q*q
        ix=baseline-(q*v)**2
        assert 0<ix<hmax and 0<iz<hmax and err<1e-12
        result.append({"source_population":rounded(p),"X_visibility":rounded(v),
                       "common_visibility_threshold":rounded(1/math.sqrt(1+v*v)),
                       "classical_raw_weighted_bound":rounded(classical),
                       "ideal_raw_weighted_score":rounded(quantum),
                       "per_shot_variance_Z_and_X":[rounded(iz),rounded(ix)],
                       "per_setting_n_for_each_1pct_tail_ideal_calibration":n,
                       "max_aggregate_systematic_radius_each_axis_to_keep_positive_gap":
                           rounded((quantum-classical)/(1+v)),
                       "fake_full_table_sup_error":rounded(err)})
    return {"round":2441,"paid_independent_equal_baths":3,"input_thermal_occupation":"1/3",
            "outcome_order":[-1,0,1],"effect_identity":[rounded(x) for x in a],
            "effect_axis":[rounded(x) for x in b],
            "heat_gain_for_unit_axis_state":rounded(q),
            "max_Q_squared_expectation":rounded(hmax),
            "cases":result}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check or dest.exists():
        assert dest.read_bytes()==data
    else:
        dest.write_bytes(data)
    print("2441 independent",hashlib.sha256(data).hexdigest()[:12])
