"""Two-copy energy-preserving four-site test; every launched pair has a flag."""
import argparse
import hashlib
from itertools import product
import json
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORDS = list(product((0,1),repeat=4))
OPPOSITE = np.arange(15,-1,-1)


def measure(rho):
    # The local neutral filter compresses rho tensor rho to rows (x,bar x).
    passed = rho * rho[np.ix_(OPPOSITE,OPPOSITE)]
    q = float(np.trace(passed).real)
    estimates = []
    for k in range(4):
        theta = k*np.pi/4
        one = np.array([[0,np.exp(-1j*theta)],[np.exp(1j*theta),0]])
        effect = one
        for _ in range(3):
            effect = np.kron(effect,one)
        estimates.append((-1)**k*np.trace(passed @ effect).real)
    unnormalized = float(np.mean(estimates))
    assert np.isclose(unnormalized,2*abs(rho[0,-1])**2)
    return q,unnormalized / q


def thermal(den):
    p=[]
    for word in WORDS:
        mass=1.
        for bit,last,d in zip(word,(0,2,2,0),den):
            z=1./d
            mass *= z**(last if bit else 1)/(1+z+z*z)
        p.append(mass)
    rho=np.diag(p).astype(complex)
    rho[0,0]=rho[-1,-1]=(p[0]+p[-1])/2
    rho[0,-1]=1j*(p[0]-p[-1])/2
    rho[-1,0]=rho[0,-1].conjugate()
    q,c=measure(rho)
    affinity=log(p[-1]/p[0])
    s2=np.sinh(affinity/2)**2
    assert np.isclose(c,s2/(8+s2))
    # Separate analytic holdout for two independent, imperfect flying controllers.
    zeta=.3 + .8j
    m=(p[0]+p[-1])/2
    v=(p[0]-p[-1])/2
    rho[0,0],rho[-1,-1] = m+v*zeta.real,m-v*zeta.real
    rho[0,-1],rho[-1,0] = 1j*v*zeta.imag,-1j*v*zeta.imag
    finite_q,finite_c=measure(rho)
    assert np.isclose(finite_c,s2*zeta.imag**2/(8+s2*(1-zeta.real**2)))
    row={"denominators":den,"affinity_B_over_A":affinity,"pair_pass_probability":q,
         "contrast_all_pairs":q*c,"contrast_conditional":c,
         "test_zeta_03_plus_08i_pass_and_contrast":[finite_q,finite_c]}
    if c>7/8:
        # Joint design: one-sided alpha=0.05, miss probability beta=0.05.
        k=ceil(8*log(20)/(c-7/8)**2)
        row.update({"accepted_pairs_for_95pct_power_at_5pct_size":k,
                    "expected_launched_pairs_until_K_acceptances":k/q})
    return row


def boundary_examples():
    states=[]
    for mask in range(1,8):
        vec=np.zeros(16)
        vec[[0,15,mask,15-mask]]=.5
        states.append(np.outer(vec,vec))
    p1,w1=measure(states[0])
    p7,w7=measure(np.mean(states,axis=0))
    assert np.isclose(w1,.5) and np.isclose(w7,7/8)
    ghz=(np.eye(16)[0]+np.eye(16)[-1])/sqrt(2)
    cats=np.outer(ghz,ghz)
    diagonal=np.diag(np.diag(cats))
    qp,cp=measure(cats)
    qi,ci=measure(diagonal)
    # One hidden phase is shared between launches, or redrawn independently.
    states=[]
    for t in (0,np.pi):
        v=ghz.astype(complex)
        v[-1]*=np.exp(1j*t)
        states.append(np.outer(v,v.conjugate()))
    assert np.allclose(np.mean(states,axis=0),diagonal)
    qh=np.mean([measure(s)[0] for s in states])
    ch=np.mean([np.prod(measure(s)) for s in states])/qh
    assert np.isclose(qi,qp) and np.isclose(ch,cp)
    return {"one_bipartition_example":[p1,w1],"biseparable_sharp_example":[p7,w7],
            "pure_GHZ":[qp,cp],"shared_random_phase":[qh,ch],
            "independent_random_phases":[qi,ci]}


def clean(v):
    if isinstance(v, (np.floating,float)):
        return float(format(v,".10g"))
    if isinstance(v,dict):
        return {k:clean(w) for k,w in v.items()}
    if isinstance(v,list):
        return [clean(w) for w in v]
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    assert cfg["initial"]==[1]*4 and cfg["flipped"]==[0,2,2,0]
    inputs=cfg["fugacity_denominators"]
    extra=[40,2,2,40]
    data=clean({"round":2520,"enrollment":"pairs of independent launches, same rho",
                "examples":boundary_examples(),"main_inputs":[thermal(d) for d in inputs],
                "independent_positive_temperature_design":thermal(extra)})
    dest=HERE/"independent_results.json"
    buf=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    if check:
        assert json.loads(dest.read_bytes())==data
    else:
        dest.write_bytes(buf)
    print("2520 independent",hashlib.sha256(buf).hexdigest()[:12])
