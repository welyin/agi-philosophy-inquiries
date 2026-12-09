"""Independent superoperator evolution and a differential three-atom phase test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def onsite(op, i):
    factors=[op if j==i else np.eye(2) for j in range(3)]
    return np.kron(np.kron(factors[0],factors[1]),factors[2])


def propagate(L, elapsed):
    # Matrix exponential by subdivision, an absolutely convergent series and squaring.
    scaled = L*elapsed
    n = max(0,math.ceil(math.log2(max(1.,np.linalg.norm(scaled,np.inf)))))
    scaled /= 2**n
    identity = np.eye(len(scaled))
    term=identity.copy()
    ans=identity.copy().astype(complex)
    for j in range(1,27):
        term=term@scaled/j
        ans+=term
    for _ in range(n):
        ans=ans@ans
    return ans


def triple_probability(freq, three, eps):
    pairs = [(0,1,.9),(1,2,1.1),(0,2,2.6)]
    occupations = [onsite(np.diag([0.,1]),j) for j in range(3)]
    down = [onsite(np.array([[0.,1],[0,0]]),j) for j in range(3)]
    H = sum(freq*(v+v.T)/2 for v in down)
    H += sum(coeff*occupations[a]@occupations[b] for a,b,coeff in pairs)
    H[-1,-1]+=three
    unit = np.eye(8)
    L = -2j*math.pi*(np.kron(unit,H)-np.kron(H.T,unit))
    for operator in down:
        number = operator.T@operator
        L += .3*(np.kron(operator,operator)-.5*(np.kron(unit,number)+np.kron(number.T,unit)))
    final=propagate(L,.5/freq)[:,0].reshape((8,8), order="F")
    assert np.max(np.abs(final-final.conj().T))<1e-12 and np.min(np.linalg.eigvalsh(final))>=-1e-10
    probabilities=np.diag(final).real
    return float(sum(p*eps**(3-i.bit_count()) for i,p in enumerate(probabilities)))


def echo(three):
    times=.2
    def levels(bits):
        n=[(bits>>k)&1 for k in (2,1,0)]
        return sum(a*b for a,b in zip(n,[.42,-.63,.27]))+.9*n[0]*n[1]+1.1*n[1]*n[2]+2.6*n[0]*n[2]+three*math.prod(n)
    energy=np.array([levels(b) for b in range(8)])
    state=np.zeros(8,dtype=complex);state[:2]=1/math.sqrt(2)
    for swap in [6,3,6,3]:
        state*=np.exp(-2j*math.pi*energy*times/4)
        state=state[np.arange(8)^swap]
    assert np.linalg.norm(state[2:])<1e-12
    fringe=2*state[1]*state[0].conj()
    assert abs(fringe-np.exp(-2j*math.pi*three*times/4))<2e-14
    return float(np.angle(fringe))


def run():
    peaks={str(r):[triple_probability(r,three,.05) for three in (0,-4.6)] for r in (.8,1.6)}
    main=json.loads((HERE/"results.json").read_bytes())
    for r in peaks:
        for v,tag in zip(peaks[r],["additive","compensated_triple"]):
            data=main["triangle_at_selected_pi_pulse"][r][tag]["detected_all_g_to_r"][-1]
            assert abs(v-data)<2e-8
    phases=[echo(w) for w in (0,-4.6)]
    shots=1500
    complex_count_bound=math.sqrt(2)*math.sqrt(2*math.log(8/.01)/shots)
    angle_error=math.asin((complex_count_bound+.06)/.75)
    assert phases[1]-phases[0]>2*angle_error
    return {"pulse_detected_triples":peaks,"echo_angles_rad":phases,
            "prospective_phase_halfwidth_rad":angle_error,"phase_alias_period_MHz":4/.2,
            "ideal_blockade_collective_ratio":math.sqrt(3),
            "published_frequency_ratio_halfwidths_from_ideal":(1.72-math.sqrt(3))/.02}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    values=run()
    path=HERE/"independent_results.json"
    if opts.write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        compare(values,json.loads(path.read_bytes()))
        print("2973 independent time evolution and three-body energy phase checked.")
