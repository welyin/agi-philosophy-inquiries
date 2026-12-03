"""A coherent switch on the two KG material levels; verify retrodiction and feedback explicitly."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ID = np.eye(4,dtype=complex)
SWAP = ID[[0,2,1,3]]
N_C = np.diag([0,0,1,1])
N_H = np.diag([0,1,0,1])


def binary_entropy(p):
    return -sum(x*math.log(x) for x in (p,1-p) if x>0)


def outputs(p, q, eta, theta):
    rho = np.kron(np.diag([1-p,p]),np.diag([1-q,q]))
    s = np.trace(rho@SWAP).real
    a,b = math.sqrt(1-eta), math.sqrt(eta)
    fredkin = np.block([[ID,0*ID],[0*ID,SWAP]])
    switch = np.array([a,b],complex)
    joint = fredkin @ np.kron(np.outer(switch,switch),rho) @ fredkin.conj().T
    rows=[]
    for sign in (1,-1):
        bra = np.array([1.,sign*np.exp(-1j*theta)])/math.sqrt(2)
        measure = np.kron(bra.reshape(1,2),ID)
        output = measure @ joint @ measure.conj().T
        prob = np.trace(output).real
        k = (a*ID+sign*b*np.exp(-1j*theta)*SWAP)/math.sqrt(2)
        assert np.allclose(output,k@rho@k.conj().T)
        effect = k.conj().T @ k
        # Classical initial energy measurement on separate diagnostic copies.
        pre = np.diag(rho).real*np.diag(effect).real/prob
        pre_local,post_local,slopes = [],[],[]
        c = 2*sign*a*b*math.cos(theta)
        for target,n,other in ((p,N_C,q),(q,N_H,p)):
            pre_p = np.diag(n) @ pre
            post_p = np.trace(n@output).real/prob
            assert abs(pre_p-(target+c*p*q)/(1+c*s))<1e-12
            assert abs(post_p-pre_p-eta*(other-target)/(1+c*s))<1e-12
            pre_local.append(float(pre_p))
            post_local.append(float(post_p))
            slopes.append(binary_entropy(post_p)-binary_entropy(pre_p))
        purity = (np.trace(output@output)/(prob**2)).real
        singlet = np.array([0,1,-1,0])/math.sqrt(2)
        rows.append({"probability":prob,"retrodicted_initial_high_cold_hot":pre_local,
                     "final_high_cold_hot":post_local,"conditional_entropy_changes":slopes,
                     "final_joint_purity":purity,"singlet_probability_conditional":
                         float(np.vdot(singlet,output@singlet).real/prob)})
    return rows


def feedback(eta, echo):
    a,b = math.sqrt(1-eta),math.sqrt(eta)
    # Neutral environment contains normalized branch tags with real overlap echo.
    env0,env1 = np.array([1.,0.]), np.array([echo,math.sqrt(max(0,1-echo**2))])
    kraus = []
    for sign in (1,-1):
        reverse = a*ID + 1j*sign*b*SWAP
        for e0,e1 in zip(env0,env1):
            first = (a*ID*e0-1j*sign*b*SWAP*e1)/math.sqrt(2)
            kraus.append(reverse @ first)
    p = 2*eta*(1-eta)*(1-echo)
    for matrix in np.eye(16).reshape(16,4,4):
        actual = sum(k@matrix@k.conj().T for k in kraus)
        assert np.max(abs(actual-((1-p)*matrix+p*SWAP@matrix@SWAP)))<1e-12
    assert np.allclose(sum(k.conj().T@k for k in kraus),ID)
    return p


def calculate():
    old = json.loads((HERE/"../1882/results.json").read_text(encoding="utf-8"))
    p = float(Fraction(old["preparation"]["cold_population"]))
    q = float(Fraction(old["preparation"]["hot_population"]))
    gap = old["equation_of_state"]["gap"]
    qfull = gap*(q-p)
    xfull = old["finite_radar"]["full_exchange_mean_differential_log_volume"]
    entropy_secant = (binary_entropy(q)-binary_entropy(p))/qfull
    beta = [math.log((1-u)/u)/gap for u in [p,q]]
    post={}
    for label,theta in [("X",0.),("Y",math.pi/2)]:
        rows = outputs(p,q,.5,theta)
        average = [sum(row["probability"]*row["conditional_entropy_changes"][j] for row in rows)
                   for j in (0,1)]
        post[label] = {"outcomes_plus_minus":rows,"consistent_conditional_entropy_gains":average,
                       "consistent_entropy_per_signed_heat":[average[0]/(.5*qfull),average[1]/(-.5*qfull)]}
    assert abs(post["X"]["outcomes_plus_minus"][1]["singlet_probability_conditional"]-1)<1e-13
    probe_eta = 0.00001
    rows = outputs(p,q,probe_eta,0.)
    weak=[]
    r = (1-p)*(1-q)+p*q
    for i,u in enumerate([p,q]):
        other = [q,p][i]
        actual_q = gap*probe_eta*(other-u)
        correct = sum(row["probability"]*row["conditional_entropy_changes"][i] for row in rows)/actual_q
        mismatched = (sum(row["probability"]*binary_entropy(row["final_high_cold_hot"][i]) for row in rows)
                      - binary_entropy(u))/actual_q
        info_slope = 2*(p*q-u*r)**2/(u*(1-u))
        apparent = beta[i] - info_slope/(gap*(other-u))
        assert abs(correct-beta[i])<.002 and abs(mismatched-apparent)<.002
        weak.append({"initial_beta":beta[i],"consistent_at_eta_1e_minus5":correct,
                     "initial_retrodictive_information_per_eta":info_slope,
                     "mismatched_inference_limit":apparent,"mismatched_at_eta_1e_minus5":mismatched})
    bench = {}
    for echo in [0.,.5,.9,1.]:
        fraction=feedback(.5,echo)
        bench[str(echo)] = {"net_swap":fraction,"cold_mean_heat_after_two_gates":qfull*fraction,
                            "mean_log_volume_after_two_gates":xfull*fraction}
    return {"cold_hot":[p,q],"equilibrium_secant_if_pre_Z_known":entropy_secant,
            "one_gate_eta_half_no_filter":{"cold_mean_heat":qfull/2,"box_log_volume":xfull/2},
            "post_equatorial":post,"weak_X_cold_hot":weak,"Y_feedback_vs_copy_overlap":bench,
            "dual_rail_control_minimum_internal_energy":
                sum(old["equation_of_state"]["low_high_energies"])}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return 0.0 if abs(x)<1e-12 else float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=rounded(calculate())
    body=json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result==json.loads(path.read_text(encoding="utf-8")),"stored results differ"
    else:
        path.write_text(body,encoding="utf-8")
    print("1885 independent",hashlib.sha256(body.encode()).hexdigest()[:12])
