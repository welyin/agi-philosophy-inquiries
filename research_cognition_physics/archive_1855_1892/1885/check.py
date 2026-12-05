"""Use the same KG materials and four-dimensional conserving collisions for all records."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def h(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def entropy(rho):
    probabilities = np.linalg.eigvalsh(rho)
    return -sum(x*math.log(x) for x in probabilities if x>1e-14)


def marginal(rho):
    four = rho.reshape(2,2,2,2)
    return [np.trace(four,axis1=1,axis2=3),np.trace(four,axis1=0,axis2=2)]


def operator(angle):
    u = np.eye(4, dtype=complex)
    c,s = math.cos(angle),-1j*math.sin(angle)
    u[1:3,1:3] = [[c,s],[s,c]]
    return u


def shot(rho, theta):
    u=operator(theta)
    return u@rho@u.conj().T


def score(rho0, rho1, eta, false, true):
    weights = np.array([[(1-eta)*(1-false),eta*(1-true)],
                        [(1-eta)*false,eta*true]])
    locals0,locals1=marginal(rho0),marginal(rho1)
    base=np.array([entropy(a) for a in locals0])
    explicit=(1-eta)*base+eta*np.array([entropy(b) for b in locals1])
    learnt=np.zeros(2)
    for w0,w1 in weights:
        total=w0+w1
        if total:
            locals_z=marginal((w0*rho0+w1*rho1)/total)
            learnt+=total*np.array([entropy(b) for b in locals_z])
    mutual_one=sum(entropy(b) for b in locals1)-entropy(rho1)
    record_information=learnt-explicit
    assert np.all(record_information>=-1e-13)
    assert abs(sum(learnt-base)-eta*mutual_one-sum(record_information))<1e-12
    return learnt-base,eta*mutual_one,record_information


def calculate():
    old=json.loads((HERE/CFG["old_heat_and_radar"]).read_bytes())
    pc,ph=(float(Fraction(old["preparation"][k])) for k in ("cold_population","hot_population"))
    coeff=old["equation_of_state"]["force_per_absorbed_heat"]
    gap=old["equation_of_state"]["gap"]
    d=ph-pc
    signed=np.array([d,-d])
    pops=np.array([pc,ph])
    base=np.array([h(pc),h(ph)])
    tangent=np.log((1-pops)/pops)/(coeff*gap)
    qstar=coeff*gap*signed
    rho=np.kron(np.diag([1-pc,pc]),np.diag([1-ph,ph]))
    energy=np.diag([0,gap,gap,2*gap])
    finite,rare=[],[]
    records=CFG["records_false_positive_true_positive"]
    for t in CFG["transfer_given_activation"]:
        theta=math.asin(math.sqrt(t))
        u=operator(theta)
        assert np.allclose(u@energy,energy@u)
        after=shot(rho,theta)
        assert np.allclose([x[1,1].real for x in marginal(after)],pops+t*signed)
        forward_secant=(np.array([h(p) for p in pops+t*signed])-base)/(t*qstar)
        for name,(false,true) in records.items():
            alpha=(true if false==0 else 0)+(1-true if false==1 else 0)
            slopes=(1-alpha)*tangent+alpha*forward_secant
            # Independent finite difference with conditioning, small positive eta.
            delta=1e-7
            val,_,_=score(rho,after,delta,false,true)
            assert np.max(np.abs(val/(delta*t*qstar)-slopes)) < 0.0002
            rare.append({"t":t,"record":name,"exclusive_fraction":alpha,"cold_hot_slopes":list(slopes)})
            for eta in CFG["gate_activation_rates"]:
                ds,im,info=score(rho,after,eta,false,true)
                finite.append({"eta":eta,"t":t,"record":name,"entropy_change":list(ds),
                    "cold_hot_secants":list(ds/(eta*t*qstar)),
                    "intrinsic_pair_mutual_information_weight":im,
                    "unrevealed_action_information":list(info)})
    # Double scaling of symmetric false positives with fixed lambda and eta -> 0.
    scaling=[]
    for lam in CFG["scaling_false_positive_over_activation"]:
        effective=np.array([h(p) for p in pops+signed/(1+lam)])
        expected=(1+lam)*(effective-base)/qstar
        eta=1e-6
        ds,_,_=score(rho,shot(rho,math.pi/2),eta,lam*eta,1-lam*eta)
        assert np.max(np.abs(ds/(eta*qstar)-expected)) < 0.0004
        scaling.append({"false_positive_over_eta":lam,"limit_slopes":list(expected)})
    config=CFG["independent_analyser"]
    angle=config["coherent_angle_units_pi"]*math.pi
    probe=config["additional_angle_units_pi"]*math.pi
    mixed=(rho+shot(rho,math.pi/2))/2
    coherent=shot(rho,angle)
    assert np.allclose(np.diag(mixed),np.diag(coherent))
    for x,y in zip(marginal(mixed),marginal(coherent)):
        assert np.allclose(x,y)
    outputs=[marginal(shot(state,probe))[0][1,1].real for state in [mixed,coherent]]
    assert np.allclose(outputs,[(pc+ph)/2,pc])
    geometric_mean=old["finite_radar"]["full_exchange_mean_differential_log_volume"]/2
    gap_in_record=outputs[0]-outputs[1]
    n=math.ceil(2*math.log(2/CFG["witness_iid_failure"])/gap_in_record**2)
    return {"rare_gate_slopes":rare,"finite_secants":finite,"scaling_limit":scaling,
            "tangent_coincidence_blind_half_activation":math.log((2-pc-ph)/(pc+ph))/(coeff*gap),
            "independent_analyser":{"old_log_volume_shift_before_analyser_both":geometric_mean,
               "born_heat_before_analyser_both":gap*d/2,
               "cold_high_after_further_three_quarters_pulse_random_vs_coherent":outputs,
               "contrast":gap_in_record,"iid_trials_vs_midpoint_two_tail_each":n}}


def rounded(x):
    if isinstance(x,list):
        return [rounded(y) for y in x]
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(float,np.floating)):
        return round(float(x),10)
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output=rounded(calculate())
    target=HERE/"results.json"
    if parser.parse_args().check:
        if output!=json.loads(target.read_bytes()):
            raise SystemExit("Recomputed 1885 thermomechanical receipts differ.")
        print("1885 verified",hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
