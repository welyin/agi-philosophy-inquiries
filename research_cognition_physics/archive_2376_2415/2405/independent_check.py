"""Keep both old readouts fixed and minimize physical terminal changes."""
import argparse
import hashlib
import itertools
import json
from math import sqrt
from pathlib import Path
import numpy as np

SIGNS=(-1,1)


def check_setting(k):
    keep=sqrt(1-k*k)
    z=np.diag([1.,-1.])
    swap=np.array([[0.,1.],[1.,0.]])
    unitary=-np.eye(2)/2+1j*sqrt(3)*swap/2
    read={r:np.diag(np.sqrt((1+r*k*np.diag(z))/2)) for r in SIGNS}
    probs={}
    latent={}
    quantum={}
    plus_mean=max(-1.,-(1+3*keep)/2)
    minus_mean=(1-keep)/2
    for r,s,q in itertools.product(SIGNS,repeat=3):
        evolution=unitary @ read[s] @ unitary @ read[r]
        state=evolution @ evolution.conj().T / 2
        quantum[r,s,q]=(state[0,0] if q==1 else state[1,1]).real
        # Calibrated biased-coin observations of two fixed latent signs.
        total=0.
        for x,y in itertools.product(SIGNS,repeat=2):
            w=(1-.5*x*y)/4
            tail=x*(plus_mean if x==y else minus_mean)
            total+=w*(1+r*k*x)/2*(1+s*k*y)/2*(1+q*tail)/2
        latent[r,s,q]=total
        probs[r,s,q]=(1-k*k*r*s/2-k*s*q/2+k*(1-3*keep)*r*q/4)/8
    assert max(abs(quantum[o]-probs[o]) for o in probs)<2e-14
    changed=0.
    for r,s in itertools.product(SIGNS,repeat=2):
        base=np.array([latent[r,s,q] for q in SIGNS])
        desired=np.array([probs[r,s,q] for q in SIGNS])
        assert abs(base.sum()-desired.sum()) < 2e-14
        correction=max(0.,*(desired-base))
        if correction>1e-15:
            donor=int(np.argmax(base-desired))
            fraction=correction/base[donor]
            assert 0 < fraction <= 1 + 1e-10
            base[donor]-=correction
            base[1-donor]+=correction
        assert max(abs(base-desired))<2e-14
        changed+=correction
    minimum=k*max(3*keep-1,0)/16
    assert abs(changed-minimum)<2e-14
    return {"gain":round(k,10),"overlap":round(keep,10),
            "minimum_terminal_flip_fraction":round(minimum,10),
            "unrestricted_record_TV_from_same_three_correlations":round(k*k*max(3*keep-1,0)/(8*(1+k)),10)}


def results():
    optimal_overlap=(1+sqrt(73))/12
    optimal_gain=sqrt(1-optimal_overlap**2)
    grid=(.1,.3,.6,optimal_gain,.8,.94,.96,1.)
    return {"sample": [check_setting(k) for k in grid],
            "optimal_gain_for_terminal_only_changes":round(optimal_gain,10),
            "maximum_required_fraction":round(optimal_gain*(3*optimal_overlap-1)/16,10)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    checking=cli.parse_args().check
    blob=(json.dumps(results(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if checking or path.exists():
        assert path.read_bytes()==blob
    else:
        with path.open("xb") as fp:
            fp.write(blob)
    print("2405 independent",hashlib.sha256(blob).hexdigest()[:12])
