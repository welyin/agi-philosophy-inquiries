"""Identify actual number-preserving exchange lines and test a real finite Ramsey bridge."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PAIRS=list(itertools.combinations(range(3),2))
STATES=list(itertools.product(range(2),range(2),range(2),range(3)))
NAMES=["epsilon","h_A","h_B","h_C","alpha","U_AB","U_AC","U_BC","V_A","V_B","V_C",
       "ABC","bank_AB","bank_AC","bank_BC","bank2_A","bank2_B","bank2_C"]


def features(state):
    a,b,c,k=state
    n=(a,b,c)
    pairs=[n[i]*n[j] for i,j in PAIRS]
    two=k*(k-1)//2
    return [k,a,b,c,two,*pairs,*(k*v for v in n),a*b*c,*(k*v for v in pairs),*(two*v for v in n)]


def edges(total):
    for s in STATES:
        if sum(s)!=total or s[3]==0:
            continue
        for i in range(3):
            if s[i]:
                continue
            out=list(s)
            out[i]=1
            out[3]-=1
            yield s,tuple(out),i


def sub(a,b):
    return [x-y for x,y in zip(a,b)]


def rank(matrix):
    # Rational elimination, without numerical tolerances.
    if not matrix:
        return 0
    a=[[Fraction(k) for k in row] for row in matrix]
    r=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(r,len(a)) if a[i][j]),None)
        if pivot is None:
            continue
        a[r],a[pivot]=a[pivot],a[r]
        a[r]=[v/a[r][j] for v in a[r]]
        for i in range(r+1,len(a)):
            c=a[i][j]
            a[i]=[u-c*v for u,v in zip(a[i],a[r])]
        r+=1
    return r


def pair_lines():
    rows={n:[sub(features(t),features(s)) for s,t,_ in edges(n)] for n in range(1,6)}
    first=rows[1]+rows[2]
    all3=first+rows[3]
    allr=[row for n in rows for row in rows[n]]
    assert [len(rows[n]) for n in (1,2,3)]==[3,9,9]
    assert rank([v[:11] for v in first])==rank([v[:11] for v in allr])==9
    assert rank(first)==9 and rank(all3)==rank(allr)==15
    assert rank([v[11:] for v in rows[3]])==6
    incidence=[]
    for n in range(1,6):
        for s,t,_ in edges(n):
            incidence.append([int(x==t)-int(x==s) for x in STATES])
    assert rank(incidence)==18
    null1=[1]*4+[0]*14
    null2=[0]*4+[1]*7+[0]*7
    null3=[0]*11+[1]*7
    for s in STATES:
        for k,vec in enumerate([null1,null2,null3],1):
            assert sum(x*y for x,y in zip(vec,features(s)))==math.comb(sum(s),k)
    assert all(sum(x*y for x,y in zip(row,vec))==0 for row in allr for vec in (null1,null2,null3))
    hz=[10_000_000,10_000_013,9_999_992,10_000_003,7,19,-4,12,11,-6,5]+[0]*7
    def difference(s,t):
        return sum(x*y for x,y in zip(sub(features(t),features(s)),hz))
    d={}
    for n in (1,2):
        for s,t,i in edges(n):
            d[i,tuple(j for j in range(3) if s[j]),s[3]]=difference(s,t)
    held=[]
    for s,t,i in edges(3):
        occ=tuple(j for j in range(3) if s[j])
        base=d[i,(),1]
        pred=(base+(s[3]-1)*(d[i,(),2]-base)+sum(d[i,(j,),1]-base for j in occ))
        assert pred==difference(s,t)
        held.append(["".join(str(b) for b in s[:3]),s[3],"ABC"[i],pred])
    return {"parameter_order_Hz":NAMES,"illustration_coefficients_Hz":hz,
            "signed_line_counts_N1_N2_N3":[3,9,9],"quadratic_rank_N_le_2_or_all":9,
            "cubic_rank_N_le_2_then_N_le_3":[9,15],"N3_new_independent_cubic_lines":6,
            "general_diagonal_24_levels_all_shell_rank":18,
            "N3_holdout_initial_ABC_bank_accessed_site_line_Hz":held}


def ramsey(delta_hz,g_hz,wait,phase):
    duration=1/(8*g_hz)
    def pulse(p):
        # Constant subtracted; the actual diagonal detuning remains live even during pulses.
        h=2*math.pi*np.array([[-delta_hz/2,g_hz*np.exp(-1j*p)],
                              [g_hz*np.exp(1j*p),delta_hz/2]],dtype=complex)
        omega=2*math.pi*math.hypot(g_hz,delta_hz/2)
        return math.cos(omega*duration)*np.eye(2)-1j*math.sin(omega*duration)*h/omega
    free=np.diag([1,np.exp(-2j*math.pi*delta_hz*wait)])
    u=pulse(phase)@free@pulse(0.)
    assert np.max(np.abs(u.conj().T@u-np.eye(2))) < 1e-14
    probability=float(abs(u[1,0])**2)
    ideal=(1+math.cos(2*math.pi*delta_hz*wait+phase))/2
    bound=2*math.pi*abs(delta_hz)*duration
    assert abs(probability-ideal)<bound+2e-15
    return probability


def calculate():
    out=pair_lines()
    values=[]
    for extra in (0.,2.5):
        delta=[5*b+extra*math.comb(b,2) for b in (0,1,2)]
        assert delta[2]-2*delta[1]+delta[0]==extra
        probs=[ramsey(v,1000.,.1,-math.pi/2) for v in delta]
        visibility=[complex(2*ramsey(v,1000.,.1,0)-1,2*p-1) for v,p in zip(delta,probs)]
        ideal_vis=[np.exp(2j*math.pi*v*.1) for v in delta]
        assert abs(ideal_vis[2]*ideal_vis[0]*ideal_vis[1].conjugate()**2-np.exp(2j*math.pi*extra*.1))<1e-14
        values.append({"kappa_Hz":extra,"site_minus_reference_Hz":delta,
                       "all_trial_C_excited_prob_at_minus_pi_over_2":probs,
                       "actual_three_fringe_product_real_imag":[
                           float(v) for v in (lambda c:(c.real,c.imag))(
                               visibility[2]*visibility[0]*visibility[1].conjugate()**2)]})
    sep=values[1]["all_trial_C_excited_prob_at_minus_pi_over_2"][2]-values[0]["all_trial_C_excited_prob_at_minus_pi_over_2"][2]
    assert sep>.48
    out.update({"reference_gap_Hz":10_000_003,"pulse_coupling_cycles_per_s":1000,
                "one_pulse_duration_s":.000125,"free_evolution_s":.1,
                "two_models":values,"held_probability_gap":sep,
                "max_two_pulse_probability_error_bound":2*math.pi*12.5*.000125})
    return out


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,float):
        return round(x,10) if abs(x)>5e-11 else 0.
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=json.dumps(tidy(calculate()),ensure_ascii=False,indent=2)
    dest=HERE/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8"))==json.loads(out)
    else:
        dest.write_text(out+"\n",encoding="utf-8")
    print("2181 independent PASS",hashlib.sha256(out.encode()).hexdigest()[:12])
