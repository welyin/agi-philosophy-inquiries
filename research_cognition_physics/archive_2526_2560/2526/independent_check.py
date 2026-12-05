"""Old-partner limits for noisy and repeated public stock receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def fidelity(prior, posterior):
    return (math.sqrt(prior*posterior)+math.sqrt((1-prior)*(1-posterior)))**2


def ladder(p,a,b,k):
    """Mean entanglement fidelity when fresh readout noise probes the same stock."""
    affinity=math.sqrt(a*b)+math.sqrt((1-a)*(1-b))
    closed=p**2+(1-p)**2+2*p*(1-p)*affinity**k
    total=0.0
    for positives in range(k+1):
        t=a**positives*(1-a)**(k-positives)
        u=b**positives*(1-b)**(k-positives)
        total += math.comb(k,positives)*(p*math.sqrt(t)+(1-p)*math.sqrt(u))**2
    assert abs(closed-total)<4e-14
    return closed


def finite_model():
    d=7
    effect=np.diag([math.sqrt(0.8)]*2+[math.sqrt(0.05)]*5)
    phi=np.eye(d).ravel()/math.sqrt(d)
    branch=np.kron(effect,np.eye(d))@phi
    success=np.vdot(branch,branch).real
    overlap=abs(np.vdot(phi,branch))**2/success
    assert abs(overlap-fidelity(2/7,(2/7)*.8/success))<1e-13
    return round(overlap,11)


def report():
    previous=json.loads((HERE.parent/"../archive_2486_2525/2525/results.json").read_text(encoding="utf8"))
    prior=previous["cases"]["original"]["predeclared_success"]
    return {"eligible_prior":prior,"old_return_conditional_bounds":{
            str(g):round(fidelity(prior,g),11) for g in [1,.99,.9,prior]},
            "readout_TPR_FPR":[.9,.01],
            "averaged_old_return_repetitions":{
                str(k):{"thermal_prior":round(ladder(prior,.9,.01,k),11),
                        "balanced_probe":round(ladder(.5,.9,.01,k),11)}
                for k in [1,2,4,16]},
            "seven_word_coherent_filter_check":finite_model()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=report()
    path=HERE/"independent_results.json"
    data=json.dumps(result,indent=2)+"\n"
    if check:
        assert json.loads(path.read_text(encoding="utf8"))==result
        print("2526 independent",hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        path.write_bytes(data.encode())
