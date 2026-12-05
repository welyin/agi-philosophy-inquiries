"""Finite sideband thermometry and a two-pulse heat-interference check."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CUT = 64
MOTION_DIM = CUT+3
WORK_DIM = 4


def laguerre(n, r, x):
    # Finite polynomial at rational x for n<=22 is also checked independently below.
    prev, cur = 0., 1.
    for j in range(n):
        prev, cur = cur, ((2*j+1+r-x)*cur-(j+r)*prev)/(j+1)
    return cur


def angle(n, r, eta, area):
    if n < 0:
        return 0.
    scale = math.prod(range(n+1,n+r+1))
    return area*math.exp(-eta**2/2)*eta**r*laguerre(n,r,eta**2)/math.sqrt(scale)


def occupied_spectrum(n, r, eta, area):
    return math.sin(angle(n+min(0,r), abs(r), eta, area))**2


def check_diagonal(q, eta, area):
    levels = np.arange(CUT)
    thermal = (1-q)*q**levels
    support = np.array([0,1,2,22])
    def mat(ns):
        return np.array([[1. for n in ns], list(ns),
            [occupied_spectrum(n,1,eta,area) for n in ns],
            [occupied_spectrum(n,-1,eta,area) for n in ns]])
    target = mat(levels) @ thermal
    target[:2] = [1, q/(1-q)]
    system = mat(support)
    alt = np.linalg.solve(system,target)
    assert min(alt) > 0.001 and np.linalg.norm(system@alt-target) < 1e-14
    assert np.linalg.norm(np.linalg.inv(system), ord=np.inf)*q**CUT < 1e-24
    for n in support:
        for r in (1,2):
            polynomial = sum((-eta**2)**j*math.comb(n+r,n-j)/math.factorial(j)
                             for j in range(n+1))
            assert abs(polynomial-laguerre(n,r,eta**2)) < 2e-11
    def second(ns, p):
        return [sum(w*occupied_spectrum(n,r,eta,area) for n,w in zip(ns,p))
                for r in (2,-2)]
    th2, alt2 = second(levels,thermal), second(support,alt)
    assert abs(th2[1]/th2[0]-q**2)<1e-13
    assert 0.0174 < alt2[1]/alt2[0]<0.0175
    return {"nonthermal_support": support.tolist(), "weights": alt.tolist(),
            "mean_n_and_conditional_plus_one_minus_one":target[1:].tolist(),
            "conditional_plus_two_minus_two_thermal":th2,
            "conditional_plus_two_minus_two_nonthermal":alt2,
            "two_phonon_ratio_thermal_nonthermal":[th2[1]/th2[0],alt2[1]/alt2[0]]}


def pair_pulse(state, r, sign, eta, area):
    # Sector 0: site C unexcited, heat bit high (8 units).
    # Sector 1: C excited (7 units), heat bit low. Work j costs 2 units.
    ret = state.copy()
    shift = 0 if r==1 else 1
    for n in range(MOTION_DIM):
        m = n+r
        if not 0<=m<MOTION_DIM:
            continue
        t = angle(min(n,m),1,eta,area)
        s, c = sign*math.sin(t), math.cos(t)
        for j in range(WORK_DIM-shift):
            k = j+shift
            assert 8+n+2*j == 7+m+2*k
            lower, upper = state[0,n,j], state[1,m,k]
            ret[0,n,j] = c*lower-s*upper
            ret[1,m,k] = s*lower+c*upper
    return ret


def output_atom(n, j, sign, eta, area):
    v = np.zeros((2,MOTION_DIM,WORK_DIM))
    v[0,n,j] = 1.
    u = pair_pulse(pair_pulse(v,1,1,eta,area),-1,sign,eta,area)
    assert abs(np.linalg.norm(u)-1) < 7e-15
    return u[1]


def two_pulses(q, eta, area, p_hot):
    a = lambda n: math.sin(angle(n,1,eta,area))*math.cos(angle(n+1,1,eta,area))
    b = lambda n: math.cos(angle(n,1,eta,area))*math.sin(angle(n-1,1,eta,area))
    thermal = [(1-q)*q**n for n in range(CUT)]
    baseline = p_hot*sum(p*(a(n)**2+b(n)**2) for n,p in enumerate(thermal))
    xi = math.sqrt(thermal[0]*thermal[2])/2
    amplitude = 2*p_hot*xi*a(0)*b(2)
    values = []
    for sign in (1,-1):
        # Exact positive stationary mixture: replace two diagonal states by one pure
        # vector in their same-energy block. The finite reference uses levels 1,2.
        v0, v2 = output_atom(0,2,sign,eta,area), output_atom(2,1,sign,eta,area)
        mixture = thermal[0]*np.linalg.norm(v0)**2/2+thermal[2]*np.linalg.norm(v2)**2/2
        pure = np.linalg.norm(math.sqrt(thermal[0]/2)*v0+math.sqrt(thermal[2]/2)*v2)**2
        assert abs(np.vdot(v0,v2) - sign*a(0)*b(2)) < 2e-14
        correlated = baseline+p_hot*(pure-mixture)
        assert abs(correlated-(baseline+sign*amplitude)) < 2e-14
        # Same contrast can arise from the independent mechanically coherent
        # marginal and independently prepared, phase-locked work superposition.
        m0 = (output_atom(0,1,sign,eta,area)+v0)/math.sqrt(2)
        m2 = (v2+output_atom(2,2,sign,eta,area))/math.sqrt(2)
        prod = baseline+2*p_hot*math.sqrt(thermal[0]*thermal[2])*np.vdot(m0,m2)
        assert abs(prod-correlated)<2e-14
        values.append(float(correlated))
    assert abs(values[0]-values[1]-4*p_hot*xi*a(0)*b(2))<2e-14
    return {"blue_0_then_red_stay_to_1":a(0), "blue_stay_2_then_red_to_1":b(2),
            "positive_heat_per_prepared_trial_no_cross_coherence":baseline,
            "positive_heat_per_trial_two_registered_phases":values,
            "contrast_per_trial":values[0]-values[1],
            "allowed_joint_coherence_single_pair":xi,
            "tail_probability_bound":q**CUT}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return round(x,12) if isinstance(x,(np.floating,float)) and abs(x)>1e-20 else x


def run():
    c = json.loads((HERE/"inputs.json").read_bytes())
    eta, q, hot = c["eta"], c["oscillator_Gibbs_ratio"], c["hot_bit_excited_probability"]
    area = math.pi*c["pulse_area_over_pi"]
    assert (eta, q, hot, c["hot_bit_gap_in_hbar_Omega"]) == (.45,1/3,1/4,8)
    return tidy({"diagonal_test":check_diagonal(q,eta,area),
                 "two_pulses":two_pulses(q,eta,area,hot)})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    out = json.dumps(run(),indent=2,ensure_ascii=False)
    dest = HERE/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8")) == json.loads(out)
    else:
        dest.write_text(out+"\n",encoding="utf-8")
    print("2176 independent PASS",hashlib.sha256(out.encode()).hexdigest()[:12])
