"""Use the 1934 two-path amplitudes, RF levels and two real bath energy exchanges."""
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2,dtype=complex)
Z = np.array([[1,0],[0,-1]],complex)
Y = np.array([[0,-1j],[1j,0]],complex)
X = np.array([[0,1],[1,0]],complex)
LABELS = list(product(range(2),repeat=4)) # polarization, RF balance, A, B


def old_transfer():
    folder = HERE.parent/"1934"
    spec = json.loads((folder/"inputs.json").read_text(encoding="utf-8"))
    api = runpy.run_path(str(folder/"check.py"))
    n,m,cap = [spec[k] for k in ("N","rf_initial","rf_capacity")]
    y = (math.sqrt(5)-1)/4
    gt = math.acos(math.sqrt(y))
    x = 4*y/(1+4*y)
    _,back = api["converter"](n-1,m,cap,-math.acos(math.sqrt(x)))
    out = []
    for k in (0,1):
        arm = api["accepted"](n,m,cap,x,1/n,gt,spec["raman_g_low_high"],0,"none",k)
        restored = back@arm
        assert np.linalg.norm(restored[1:])<2e-13
        out.append(restored[0]*(1j if k else 1))
    M = np.diag(out)
    assert np.allclose(M,math.sqrt(27/64*(3-math.sqrt(5))/2)*I)
    return M


def gate(axis,bath,angle,complement=0):
    plus = (I+axis)/2
    p = plus+complement*(I-plus)
    low = [i for i,l in enumerate(LABELS) if l[1]==0 and l[bath]==1]
    h = np.zeros((16,16),complex)
    for i in low:
        word = list(LABELS[i])
        for spin in range(2):
            target = word.copy()
            target[0],target[1],target[bath] = spin,1,0
            j = LABELS.index(tuple(target))
            h[j,i] = p[spin,word[0]]
            h[i,j] = h[j,i].conj()
    vals,vec = np.linalg.eigh(h)
    U=(vec*np.exp(-1j*angle*vals))@vec.conj().T
    E=np.diag([sum(l[1:]) for l in LABELS])
    assert np.allclose(U@E,E@U) and np.allclose(U.conj().T@U,np.eye(16))
    return U


def blocks(U,parent,probs,reverse):
    maps={"A":[],"B":[]}
    for b in product(range(2),repeat=2):
        p=math.prod(probs[j] if b[j] else 1-probs[j] for j in range(2))
        for f in product(range(2),repeat=2):
            i=[LABELS.index((z,int(reverse),*b)) for z in range(2)]
            j=[LABELS.index((z,int(not reverse),*f)) for z in range(2)]
            m=U[np.ix_(j,i)]
            if np.linalg.norm(m)<1e-13:
                continue
            change=[(a-c)*(-1 if reverse else 1) for a,c in zip(b,f)]
            name={(1,0):"A",(0,1):"B"}[tuple(change)]
            maps[name].append(math.sqrt(p)*(parent.conj().T@m if reverse else m@parent))
    return maps


def choi(kraus):
    return sum(np.outer(k.T.flatten(),k.T.conj().flatten()) for k in kraus)


def transposed_swap(J):
    return J.T.reshape(2,2,2,2).transpose(1,0,3,2).reshape(4,4)


def measure(kraus,rho,effect):
    return float(np.trace(effect@sum(k@rho@k.conj().T for k in kraus)).real)


def calculate(data):
    base=old_transfer()
    Ua=gate(Z,2,math.pi/3)
    Ub=gate(Y,3,math.pi/4)
    u=Ub@Ua
    probs=[data["probability_excited_A"],data["probability_excited_B"]]
    assert data["delta"]==1 and [data["RF_lower"],data["RF_upper"]]==[4,5]
    forward=blocks(u,base,probs,False)
    backward=blocks(u.conj().T,base,probs,True)
    wrong_order=blocks(Ub.conj().T@Ua.conj().T,base,probs,True)
    odds=[(1-p)/p for p in probs]
    result={"base_success":float(abs(base[0,0])**2),"thermal_backward_over_forward":odds}
    jf=[choi(v) for v in forward.values()]
    jr=[choi(v) for v in backward.values()]
    predicted=[t*transposed_swap(j) for t,j in zip(odds,jf)]
    err=max(np.linalg.norm(a-b) for a,b in zip(jr,predicted))
    assert err<1e-13
    rank=np.linalg.matrix_rank(np.stack([j.flatten() for j in jf]))
    assert rank==2
    result["tagged_Choi_error"]=float(err)
    result["number_independent_tagged_maps"]=int(rank)
    bell=np.array([1,0,0,1],complex)/math.sqrt(2)
    bellproj=np.outer(bell,bell.conj())
    tests=[("Zp_to_Zm",(I+Z)/2,(I-Z)/2),("Ym_to_Yp",(I-Y)/2,(I+Y)/2),
           ("Xp_to_Yp",(I+X)/2,(I+Y)/2)]
    checks={}
    train=[]
    reverse_obs=[]
    for name,source,sink in tests:
        f=[measure(v,source,sink) for v in forward.values()]
        b=[measure(v,sink,source) for v in backward.values()]
        checks[name]={"forward_by_A_B":f,"backward_by_A_B_swapped_preparation_effect":b,
                      "predicted_backward_total":sum(x*y for x,y in zip(f,odds)),
                      "simulated_backward_total":sum(b),
                      "reversing_each_pulse_without_reversing_order":sum(measure(v,sink,source) for v in wrong_order.values())}
        assert np.allclose(np.array(f)*odds,b)
        if len(train)<2:
            train.append(f)
            reverse_obs.append(sum(b))
    assert abs(np.linalg.det(train))>1e-7
    result["two_assays_reconstruct_thermal_odds"]=np.linalg.solve(train,reverse_obs).tolist()
    assert np.allclose(result["two_assays_reconstruct_thermal_odds"],odds)
    result["scalar_probability_tests"]=checks
    heldout = np.array(checks["Xp_to_Yp"]["forward_by_A_B"])
    eps = data["absolute_probability_error_demo"]
    inverse_norm = np.linalg.norm(np.linalg.inv(train),ord=np.inf)
    assert 2*eps*inverse_norm<1
    odds_error = inverse_norm*eps*(1+2*max(odds))/(1-2*eps*inverse_norm)
    residual_error = np.sum(heldout)*odds_error + 2*eps*(max(odds)+odds_error) + eps
    wrong_gap = abs(checks["Xp_to_Yp"]["simulated_backward_total"]
                    - checks["Xp_to_Yp"]["reversing_each_pulse_without_reversing_order"])
    assert 2*residual_error<wrong_gap
    result["heldout_absolute_error_demo"]={
        "input_probability_radius":eps,
        "inverse_matrix_infinity_norm":float(inverse_norm),
        "largest_thermal_odds_error":float(odds_error),
        "predicted_minus_measured_residual_radius":float(residual_error),
        "gap_for_wrong_heldout_pulse_order_with_correct_training":wrong_gap}
    quantum={}
    for direction,ks in [("forward",forward),("backward",backward)]:
        J=sum(choi(q) for q in ks.values())
        jp=J/2
        prob=float(np.trace(jp).real)
        hit=float(np.trace(bellproj@jp).real)
        quantum[direction]={"success":prob,"failure":1-prob,"joint_Bell_hit_per_attempt":hit,
                            "Bell_hit_given_success":hit/prob}
    result["untagged_partner_measurements"]=quantum
    partners={}
    for level in data["complement_relative_couplings"]:
        first=gate(Z,2,math.pi/3,level)
        second=gate(Y,3,math.pi/4,level)
        channel=second@first
        gates=[blocks(channel,base,probs,False),blocks(channel.conj().T,base,probs,True)]
        for j,name in enumerate(("A","B")):
            assert np.allclose(choi(gates[1][name]),odds[j]*transposed_swap(choi(gates[0][name])))
        record={}
        for name,sectors in zip(("forward","backward"),gates):
            operators=[k for items in sectors.values() for k in items]
            J=choi(operators)
            rate=float(J.trace().real/2)
            normalized=J/(2*rate)
            pt=normalized.reshape(2,2,2,2).transpose(2,1,0,3).reshape(4,4)
            ranks=[int(np.linalg.matrix_rank(k,tol=1e-11)) for k in operators]
            low=np.linalg.eigvalsh(pt)[0]
            fidelity=float(np.trace(normalized@bellproj).real)
            assert (level or max(ranks)==1) and (not level or (fidelity>.5 and low<0))
            record[name]={"real_probability_all_attempts":rate,"Bell_if_success":fidelity,
                          "partial_transpose_min_eigenvalue":float(low),"max_Kraus_rank":max(ranks)}
        partners[str(level)]=record
    result["two_material_contacts_and_unknown_partner"]=partners
    return result


def tidy(value):
    if isinstance(value,dict): return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list): return [tidy(v) for v in value]
    if isinstance(value,(float,np.floating)): return 0. if abs(value)<1e-12 else round(float(value),11)
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=tidy(calculate(inp))
    rendered=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    out=HERE/"results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Stored results differ.")
    else: out.write_text(rendered,encoding="utf-8")
    print("1935 reciprocal thermal receipts OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
