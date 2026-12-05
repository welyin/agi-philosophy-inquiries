"""Actual 2197 doublet phases, true first heat receipts and a new unknown neutral datum."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
DATA=json.loads((HERE/CFG["root_spin_data"]).read_text(encoding="utf8"))
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("old_2197",HERE/CFG["pulse_code"])
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ID=np.eye(2)
Z=np.diag([1.,-1.])
K=np.kron
CENTER=np.tile([0,1,0],4).astype(bool)
W=np.tile(np.arange(3),4)
A=np.repeat([0,0,1,1],3)
ACTIVE=np.repeat([False,True,True,False],3)
ORIGINAL=[3*j+1 for j in range(4)]


def same(a,b):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)


def clamp(x):
    return max(0.,min(1.,x))


def prepare(a,b,x,sign):
    first=math.asin(math.sqrt(x/a))
    second=-math.asin(math.sqrt(x/b))
    lower=np.diag(np.where(W==0,-1.,1.))
    base=lower@old.common_pulse((second-first)/2)@lower@old.common_pulse((second+first)/2)
    service=old.common_pulse(math.pi*CFG["first_service_angle_pi"])
    return service@np.diag(np.where(A,sign,1.))@base


def flags(r1,r2,h1,h2):
    probs=np.where(W==0,clamp(r1/h1),np.where(W==2,clamp(r2/h2),0.))
    no=np.diag(np.sqrt(1-probs))
    down=np.diag(np.sqrt(probs)*(W==0))
    up=np.diag(np.sqrt(probs)*(W==2))
    same(no@no+down@down+up@up,np.eye(12))
    return no,down,up


def run():
    pa,pb,re,_=DATA["printed_preparation_rows"][CFG["preparation_row"]]
    diag=np.kron([1-pa,pa],[1-pb,pb])
    a,b=diag[1:3]
    x=old.minimum_branch_transfer(a,b,abs(re))
    h1,h2=a-x,b-x
    assert min(h1,h2)>x
    full_source=np.diag(np.kron(diag,[0,1,0]))
    source_kets=np.eye(12)[:,ORIGINAL]
    active_projector=np.diag(ACTIVE.astype(float))
    unitaries=[prepare(a,b,x,s) for s in (1,-1)]
    rho=[u@full_source@u.T for u in unitaries]
    same(np.diag(rho[0]),np.diag(rho[1]))
    # Every proper marginal of A,B,W is also equal for opposite signs.
    for axis in range(3):
        tensor=[r.reshape(2,2,3,2,2,3) for r in rho]
        same(np.trace(tensor[0],axis1=axis,axis2=axis+3),
             np.trace(tensor[1],axis1=axis,axis2=axis+3))
    regular=old.common_pulse(math.pi/4)
    apply_z=np.diag([(-1)**(int(data)*int(A[ptr])) for ptr in range(12) for data in range(2)])
    route=K(regular.T,ID)@apply_z@K(regular,ID)
    rewards=[h1-x,h2-x]
    no,down,up=flags(*rewards,h1,h2)
    flag_prob=[]
    dephased_bell_rates=[]
    bell=np.eye(2).ravel()/math.sqrt(2)
    for sign,u,r in zip([1,-1],unitaries,rho):
        states=active_projector@no@u@source_kets
        gate=ID if sign==1 else Z
        same(route@K(states,ID),K(states,gate))
        bell_stats=[]
        for ptr in range(4):
            final=K(route,ID)@np.kron(states[:,ptr],bell)
            projected=final.reshape(12,4)@(K(gate,ID)@bell)
            bell_stats.append(np.vdot(projected,projected).real)
        same(np.dot(diag,bell_stats),4*x)
        target_bell=K(gate,ID)@bell
        bell_reader=K(np.eye(12),np.outer(target_bell,target_bell))
        erased=np.diag(np.diag(r))
        accepted=active_projector@no@erased@no@active_projector
        same(np.trace(accepted),4*x)
        routed=K(route,ID)@K(accepted,np.outer(bell,bell))@K(route.T,ID)
        dephased_bell_rates.append(float(np.trace(bell_reader@routed)))
        same(dephased_bell_rates[-1],2*x)
        rates=[np.trace(d@r@d) for d in (down,up,active_projector@no)]
        same(rates,[*rewards,4*x])
        flag_prob.append(rates)
    # Same single endpoint material can test an unknown sign with a randomly
    # guessed inverse. A wrong guess can leave the center, a correct guess never does.
    inverses=[]
    for target in range(2):
        rev=unitaries[1-target].T
        backward=rev@rho[target]@rev.T
        guess_rate=sum(np.diag(backward)[~CENTER])/2
        inverses.append(guess_rate)
        same(guess_rate,4*x-2*x*x*(1/a+1/b))
        same(np.diag(unitaries[target].T@rho[target]@unitaries[target])[~CENTER],0.)
    rows=[]
    H=h1+h2
    Rstar=h1+h2-2*x
    for frac in CFG["example_fraction_of_maximum_excursion_events_reported"]:
        budget=frac*H
        if budget<=Rstar:
            allocation=np.array(rewards)*(budget/Rstar)
        else:
            allocation=np.array(rewards)+(budget-Rstar)/2
        z,dm,upm=flags(*allocation,h1,h2)
        same(np.trace(dm@rho[0]@dm)+np.trace(upm@rho[0]@upm),budget)
        g=0.
        for slot in [1,2]:
            v=z@unitaries[0]@source_kets[:,slot]
            w=z@unitaries[1]@source_kets[:,slot]
            g+=diag[slot]*(np.vdot(v,v).real-abs(np.vdot(v,w)))
        same(g,min(4*x,2*(H-budget)))
        rows.append({"true_receipt_fraction_total":budget,"successor_gate_max":g})
    return {"a_b_x":[a,b,x],"first_heat_minus_zero_plus":[h1,1-h1-h2,h2],
            "keep_maximum_gate_true_minus_plus_and_gate":flag_prob[0],
            "conditional_true_report_probability_given_minus_plus":[rewards[0]/h1,rewards[1]/h2],
            "plateau_width":Rstar,"blind_sign_guessed_inverse_success":inverses[0],
            "bounds_all_ready":rows,"correct_remote_Bell_joint_with_gate":4*x,
            "erased_phase_correct_bell_joint_at_same_flag_rate":dephased_bell_rates[0],
            "max_correct_Bell_probability_if_forced_to_guess_after_exact_nonzero_receipt":0.5}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,np.ndarray)):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),11) or 0.
    return value


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=rounded(run())
    data=json.dumps(result,indent=2,sort_keys=True)+"\n"
    dest=HERE/"results.json"
    if args.check:
        if result!=json.loads(dest.read_text(encoding="utf8")):
            raise SystemExit("stored results differ")
    else:
        dest.write_text(data,encoding="utf8")
    print("2198 successive material gate PASS",hashlib.sha256(data.encode()).hexdigest()[:12])
