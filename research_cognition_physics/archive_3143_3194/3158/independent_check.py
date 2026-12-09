"""Color-inclusive and swap-only pole measurements from fundamental generators."""
import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np


def generators(n):
    t = []
    for a in range(n):
        for b in range(a+1,n):
            m=np.zeros((n,n),complex)
            m[a,b]=m[b,a]=.5
            t.append(m)
            m=np.zeros((n,n),complex)
            m[a,b],m[b,a]=-.5j,.5j
            t.append(m)
    for j in range(1,n):
        t.append(np.diag([1]*j+[-j]+[0]*(n-j-1))/sqrt(2*j*(j+1)))
    return np.array(t)


def calc(n, x):
    t=generators(n)
    d=len(t)
    f=np.array([[[(2j*np.trace((b@a-a@b)@c)).real for c in t] for b in t] for a in t])
    adj=-1j*f
    q=2*sum(np.kron(a,a) for a in adj)
    unit=np.eye(d*d)
    swap=unit.reshape(d,d,d,d).transpose(1,0,2,3).reshape(d*d,d*d)
    antisym=(unit-swap)/2
    bracket=f.reshape(d*d,d)
    adj_a=bracket@bracket.T/n
    proj=antisym-adj_a
    assert np.allclose(q@proj,0)
    assert np.allclose(proj@proj,proj)
    def trace(a):
        return float(np.trace(a).real)
    powers=[]
    for sign in (1,-1):
        amplitude = x*unit-sign*q
        power=amplitude@amplitude.conj().T
        powers.append({"inclusive_without_common_x_squared":trace(power)/(d*d),
                       "swap_odd_fraction":trace(antisym@power)/trace(power),
                       "odd_nonadjoint_fraction":trace(proj@power)/trace(power)})
    assert np.isclose(powers[0]["inclusive_without_common_x_squared"],x*x+4*n*n/d)
    assert np.isclose(powers[1]["inclusive_without_common_x_squared"],
                      powers[0]["inclusive_without_common_x_squared"])
    return {"n":n,"x":x,"rank_odd_nonadjoint":round(trace(proj)),"signed_forward":powers[0],
            "color_term_reversed":powers[1]}


def rounded(o):
    if isinstance(o,dict):
        return {k:rounded(v) for k,v in o.items()}
    if isinstance(o,list):
        return [rounded(v) for v in o]
    return round(o,9) if isinstance(o,float) else o


def main():
    rows=[]
    for x in (.25,.36):
        r=(x+4)/(x+2)
        x_rec=2*(2-r)/(r-1)
        assert np.isclose(x,x_rec)
        weak,color=calc(2,x_rec),calc(3,x_rec)
        rates=[o["signed_forward"]["inclusive_without_common_x_squared"] for o in (weak,color)]
        rows.append({"weak_amplitude_ratio":r, "color_to_weak_inclusive":rates[1]/rates[0],
                     "weak":weak,"color":color})
    return rounded(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=Path(__file__).with_name("independent_results.json")
    result=main()
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3158 independent result mismatch")
        print("3158 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
