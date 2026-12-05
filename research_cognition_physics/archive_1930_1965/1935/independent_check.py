"""Two fully energy-conserving completions of the same forward polarisation channel."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def device(flip):
    # Degrees of freedom are signal port, polarisation, thermal bit, paid work bit.
    labels = np.arange(16).reshape(2,2,2,2)
    u = np.eye(16)
    energy = np.empty(16)
    for bath in range(2):
        for work in range(2):
            energy[labels[:,:,bath,work].ravel()] = bath+work
    for path, chance in enumerate([1/3,1]):
        src = labels[0,:,path,0]
        dst = labels[1,:,0,path]
        z = np.diag([1, -1 if (path ^ flip) else 1])
        c, s = math.sqrt(1-chance), math.sqrt(chance)
        u[np.ix_(src,src)] = u[np.ix_(dst,dst)] = c*np.eye(2)
        u[np.ix_(dst,src)] = s*z
        u[np.ix_(src,dst)] = -s*z.T
    assert np.allclose(u.T @ u, np.eye(16))
    assert np.allclose((energy[:,None]-energy[None,:])*u,0)
    return labels,u


def process(reverse, flip):
    lab,u = device(flip)
    if reverse:
        u = u.conj().T
    choi = [np.zeros((4,4)),np.zeros((4,4))]
    adjoint = [np.zeros((4,4)),np.zeros((4,4))]
    for r in range(2):
        for w in range(2):
            for rout in range(2):
                for wout in range(2):
                    s = int(reverse)
                    k = math.sqrt([.75,.25][r]/2)*u[np.ix_(lab[1-s,:,rout,wout], lab[s,:,r,w])]
                    q = rout-r if reverse else r-rout
                    if np.any(k):
                        assert q== (w-wout if reverse else wout-w) and q in (0,1)
                        vec = k.reshape(-1)/math.sqrt(2)
                        adv = k.T.reshape(-1)/math.sqrt(2)
                        choi[q] += np.outer(vec,vec)
                        adjoint[q] += np.outer(adv,adv)
    return np.asarray(choi),np.asarray(adjoint)


def calculate():
    bell = np.eye(2).reshape(-1)/math.sqrt(2)
    forward, backwards, fidelities = [], [], []
    for flip in [False,True]:
        jf,_ = process(False, flip)
        jr,ja = process(True, flip)
        assert np.allclose(ja[0],jf[0]) and np.allclose(ja[1],3*jf[1])
        f, a = jf.sum(axis=0),ja.sum(axis=0)
        assert np.allclose((a-f)/2,jf[1])
        assert np.allclose((3*f-a)/2,jf[0])
        assert np.allclose(jf.trace(axis1=1,axis2=2),[.125,.125])
        assert np.allclose(jr.trace(axis1=1,axis2=2),[.125,.375])
        forward.append(f)
        backwards.append(a)
        fidelities.append(round(float(bell @ a @ bell / np.trace(a)),10))
    assert np.allclose(forward[0],forward[1]) and not np.allclose(backwards[0],backwards[1])
    fake = .5*np.outer(bell,bell)
    bad = float(np.linalg.eigvalsh(fake-forward[0])[0])
    assert np.isclose(bad,-.125)
    return {"forward_unconditional_heat_bins":[.125,.125], "reverse_unconditional_heat_bins":[.125,.375],
            "forward_conditional_partner_fidelity_both":.5, "reverse_conditional_partner_fidelities":fidelities,
            "false_reverse_passes_total_rate_but_minimum_residual_eigenvalue":round(bad,10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    out=json.dumps(data,indent=2)+"\n"
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf8"))==data
    else:
        target.write_text(out,encoding="utf8")
    print("1935 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
