"""Exact finite-rate changes of four local references and a certified all-time consensus loss."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def make(n,g,delta):
    h=np.zeros((2**n,2**n))
    for word in range(2**n):
        b=[(word>>j)&1 for j in range(n)]
        h[word,word]=delta*sum(x!=y for x,y in zip(b,b[1:]))
        for j in range(n):
            if (j==0 or b[j-1]) and (j==n-1 or not b[j+1]):
                h[word^(1<<j),word]=g
    assert np.allclose(h,h.T)
    return h


def case(n,g,delta):
    full=make(n,g,delta)
    ids=[(1<<k)-1 for k in range(n+1)]
    other=[i for i in range(2**n) if i not in ids]
    assert not np.any(full[np.ix_(ids,other)])
    h=full[np.ix_(ids,ids)]
    e,v=np.linalg.eigh(h)
    v*=np.where(v[0]<0,-1,1)
    assert np.allclose(v[::-1,0],v[:,0]) and np.allclose(v[::-1,1],-v[:,1])
    left,right=(v[:,0]+v[:,1])/math.sqrt(2),(v[:,0]-v[:,1])/math.sqrt(2)
    time=math.pi/(e[1]-e[0])
    moved=v@((v.T@left)*np.exp(-1j*e*time))
    error=1-abs(np.vdot(right,moved))**2
    assert abs(error)<1e-12
    leak=(sum(v[1:-1,0]**2)+sum(v[1:-1,1]**2))/2
    assert abs(np.dot(v[1:-1,0],v[1:-1,1]))<1e-12
    # At the rightmost site, the bit can change only on the final edge of the invariant path.
    dp=abs(right[-1]**2-left[-1]**2)
    bound=g*(2*math.sqrt(leak*(1-leak))+leak)
    # The diagonal energy cost and controls on which the site is only a condition commute
    # with its label; only the last site's actual flip contributes to this tighter bound.
    assert dp<time*bound
    phase_transfer=(v[0]**2*np.exp(-1j*e*time))@np.where(v[-1]*v[0]>0,1,-1)
    return dict(cost=delta, gap=float(e[1]-e[0]), transfer_time=time, leakage_exact_all_time=leak,
                initial_correct_code_probability=left[0]**2, final_correct_code_probability=right[-1]**2,
                right_bit_gain=dp, time_lower_bound=dp/bound, dressed_infidelity=abs(error),
                bare_to_bare_probability=abs(phase_transfer)**2)


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    return dict(sites=cfg["sites"], scheduled_flip_time=cfg["sites"]*math.pi/(2*cfg["flip"]),
                coherent_tunneling=[case(cfg["sites"],cfg["flip"],d) for d in cfg["domain_wall_costs"]])


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=calc()
    out=HERE/"results.json"
    if ap.parse_args().check:
        assert close(data,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
