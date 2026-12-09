"""Which fixed-number optical-to-mechanical qubit tests certify a partner?"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
sigma = np.array([X,Y,Z])
x,y,z = np.eye(3)
weights = np.array([1,1,2,2])/6
axes = [z,-z,x,y]
phi = np.array([1,0,0,1], dtype=complex)/math.sqrt(2)


def density(r):
    return (I+np.einsum("a,aij->ij",r,sigma))/2


def score(channel):
    def read(direction):
        state = density(direction)
        out = channel(state)
        return np.trace(out).real, np.trace(state@out).real
    p_i,c_i = np.array([read(k) for k in axes]).T
    p = np.mean(p_i[:2])
    u45 = np.trace((X+Y)/math.sqrt(2) @ channel(I/2)).real
    q = weights @ (c_i - p_i/2)
    fidelity = (p+6*q-math.sqrt(2)*u45)/(4*p)
    block = np.block([[channel(np.outer(I[i],I[j])) for j in range(2)] for i in range(2)])/2
    assert np.isclose(np.trace(block),p) and np.min(np.linalg.eigvalsh(block))>-1e-12
    assert abs(np.vdot(phi,block@phi)/p-fidelity)<1e-12
    return {"four_conditional_fidelities":(c_i/p_i).tolist(),"acceptances":p_i.tolist(),
            "weighted_conditional_average":float(weights@(c_i/p_i)),
            "success_mixed":p,"mixed_output_45_unnormalized":u45,
            "direct_and_reconstructed_conditional_Choi_fidelity":fidelity}


def prepare_after_z(state,component):
    return (state[0,0]*density([component,component,component])
            +state[1,1]*density([component,component,-component]))


def run():
    compare = {"isotropic":score(lambda s: 0.5*s + 0.5*np.trace(s)*I/2),
               "measured_and_prepared":score(lambda s:prepare_after_z(s,0.5)),
               "optimal_measured_and_prepared":score(lambda s:prepare_after_z(s,1/math.sqrt(3)))}
    for name in ["isotropic","measured_and_prepared"]:
        assert np.isclose(compare[name]["weighted_conditional_average"],0.75)
    assert np.isclose(compare["optimal_measured_and_prepared"]["weighted_conditional_average"],(1+1/math.sqrt(3))/2)
    filter_op = np.array([[0.7,0.09j],[0.13,0.42]])
    assert max(np.linalg.svd(filter_op,compute_uv=False))<=1
    compare["unequal_success_physical_filter"]=score(lambda s:filter_op@s@filter_op.conj().T)
    count=np.array([110,102,100,99])
    f=(5.2555-5.2474)*1e9
    return {"channels":compare,"paper_counts":count.tolist(),"reported_score":0.750,"reported_width":0.017,
            "one_setting_threshold_central":(6*0.750-4)/math.sqrt(2),
            "one_setting_threshold_one_width_lower":(6*0.733-4)/math.sqrt(2),
            "beat_period_ns":1e9/f,"opposite_relative_phase_delay_ns":0.5e9/f,
            "measured_triple_coincidence_per_trial":4.3e-9}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=run()
    if p.parse_args().check:
        verify(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3242 independent: four inputs, tight classical score and one mixed-input readout verified")
