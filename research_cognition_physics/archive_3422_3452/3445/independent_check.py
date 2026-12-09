"""Actual Z2 column flip, energy measurement, and support release."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SHAPE=(6,6,8)
M1,M2,SUPPORT,READ_SPRING=2.,3.,30.,1.2


def signs(x,i,j):
    def translate(a,k):
        a=list(a)
        a[k]=(a[k]+1)%SHAPE[k]
        return tuple(a)
    def link(at,k):
        return -1 if k==1 and at[:2]==(0,0) else 1
    return (link(x,i),link(translate(x,i),j),link(translate(x,j),i),link(x,j))


def ring(weights):
    h=np.zeros((4,4))
    for i,s in enumerate(weights):
        h[i,(i+1)%4]=h[(i+1)%4,i]=-s
    vals,basis=np.linalg.eigh(h)
    hits=(np.ones(4)@basis/2)**2
    return [[round(float(a),10),float(sum(hits[abs(vals-a)<1e-9]))]
            for a in np.unique(np.round(vals,10))]


def topology():
    count={}
    for x in itertools.product(*(range(n) for n in SHAPE)):
        for i,j in itertools.combinations(range(3),2):
            signature=signs(x,i,j)
            name=f"{i}{j}_{signature.count(-1)}"
            if name not in count:
                count[name]=[0,ring(signature)]
            count[name][0]+=1
    assert count["01_1"][0]==16 and count["12_2"][0]==8
    assert abs(count["12_2"][1][1][1]-1)<1e-12
    return count


def released(xy_work,s,step):
    # q is the full eight-layer length change, y an independent remote displacement.
    rest=72*s/SUPPORT
    def rhs(state):
        q,y,p,v=state
        a=math.exp(-s*q/8)
        force=-SUPPORT*(q-rest)+(s/8)*(xy_work-576)*a-READ_SPRING*(q-y)
        return np.array([p/M1,v/M2,force,READ_SPRING*(q-y)])
    def delta_energy(state):
        q,y,p,v=state
        return (p*p/(2*M1)+v*v/(2*M2)+.5*SUPPORT*(q*q-2*q*rest)
                +.5*READ_SPRING*(q-y)**2+(xy_work-576)*math.expm1(-s*q/8))
    state=np.zeros(4)
    rows=[]
    for j in range(1,round(.8/step)+1):
        a=rhs(state)
        b=rhs(state+step*a/2)
        c=rhs(state+step*b/2)
        d=rhs(state+step*c)
        state+=step*(a+2*b+2*c+d)/6
        assert abs(state[0])<.65
        if j in (round(.4/step),round(.8/step)):
            assert abs(delta_energy(state))<2e-8 and abs(state[0])<1
            rows.append(state.copy())
    return np.array(rows)


def run():
    faces=topology()
    prob=faces["01_1"][1][-1][1]
    ks=np.arange(17)
    work=16*(2-math.sqrt(2))+2*math.sqrt(2)*ks
    odds=np.array([math.comb(16,int(k))*prob**k*(1-prob)**(16-k) for k in ks])
    total=work+16
    assert abs(odds@total-32)<1e-9 and abs(odds@(total-32)**2-16)<1e-9
    output={}
    for s in (-1,0,1):
        states=np.array([released(w,s,.005) for w in work])
        fine=np.array([released(w,s,.0025) for w in work])
        means=np.einsum("i,ijk->jk",odds,fine)
        assert abs(states-fine).max()<5e-8
        cold=released(work[0],s,.0025)
        output[str(s)]={"immediate_mean_tension_change":-s*(odds@work)/8,
                        "ground_tension_change":-s*work[0]/8,
                        "remote_y_quenched":means[:,1].tolist(),"remote_p_quenched":means[:,3].tolist(),
                        "remote_y_relaxed":cold[:,1].tolist(),
                        "largest_abs_q_in_sampled_times":abs(fine[:,:,0]).max(),
                        "remote_y_fourth_time_derivative_at_release":READ_SPRING*s*(odds@work)/(8*M1*M2)}
    return {"face_counts_and_final_energy_weights":faces,
            "total_ground_work":work[0],"sudden_mean_total_work":odds@total,
            "sudden_total_work_variance":odds@(total-32)**2,
            "lowest_possible_measured_sudden_work":min(total),
            "probability_all_flux_faces_ground":(1-prob)**16,
            "whole_sample_echo_probability_at_half_period":(1-4*prob*(1-prob))**16,
            "mechanical_readout_times":[.4,.8],"mechanical_controls":output}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_text(encoding="utf-8")))
        print("3445 independent OK: microscopic membrane, dark electric energy, support response")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
