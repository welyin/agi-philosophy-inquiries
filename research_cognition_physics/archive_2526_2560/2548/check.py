"""Sector sums and finite Gibbs-packet work transfer without a spatial spin reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def h(p):
    if p in (0.,1.):
        return 0.
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def normalized(log_weights):
    top=np.max(log_weights)
    z=top+np.log(np.sum(np.exp(log_weights-top)))
    return np.exp(log_weights-z), z


def log_sinh(a):
    return a+np.log(-np.expm1(-2*a))-np.log(2.)


def clean(value):
    return 0. if abs(value)<1e-10 else round(float(value),9)


def packet(n,q):
    u=math.sqrt(max(0.,1-4*q))
    ticks=np.arange(n%2,n+1,2)
    spins=ticks/2
    mult=[]
    for j2 in ticks:
        k=(n-int(j2))//2
        mult.append(math.comb(n,k)*(n-2*k+1)//(n-k+1))
    dim=np.array([math.log(m)+math.log(t+1) for m,t in zip(mult,ticks)])
    xx=spins*(spins+1)/n
    if u:
        eta=np.arctanh(u)
        lam=2*eta/u
        log_p=dim-np.log(ticks+1)+log_sinh((ticks+1)*eta)-log_sinh(eta)-n*np.log(2*np.cosh(eta))
    else:
        lam=0.
        log_p=dim-n*math.log(2)
    p,resid=normalized(log_p)
    assert abs(resid)<1e-9
    mu=float(p@xx)
    assert abs(mu-(3+(n-1)*u*u)/4)<1e-8
    source_entropy=-np.sum(p*(log_p-dim))
    known=n*(math.log(2)-h((1-u)/2))
    direction_loss=source_entropy-n*h((1-u)/2)
    assert -1e-8<=direction_loss<=math.log(n+1)+1e-8
    count=math.ceil(4*math.sqrt(n))
    values=np.linspace(lam,0,count+1)
    means=[]
    for l in values:
        probs,z=normalized(dim+l*xx)
        means.append(probs@xx)
    _,logz=normalized(dim+lam*xx)
    quasi=lam*mu+n*np.log(2)-logz
    finite=lam*mu-(lam/count)*sum(means[:-1])
    assert quasi>=known-2*np.log(n+1)-1e-8
    assert finite<=quasi+1e-8 and quasi-finite<=lam*np.ptp(xx)/count+1e-8
    assert quasi<=known-direction_loss+1e-8
    guard=int(round(count*n*np.ptp(xx))) if lam else 0
    width=n**3+1
    cost=math.log1p(2*guard/width)
    return {"n":n,"q":q,"temperature_scaled_coupling":clean(lam),"thermal_packets":count+1,
            "initial_width":width,"guard_each_side":guard,
            "per_accepted_spin":{"ideal_with_axis":clean(known/n),"orientation_loss":clean(direction_loss/n),
            "one_parameter_quasistatic":clean(quasi/n),"finite_mean_transfer":clean(finite/n),
            "finite_store_free_energy_lower_bound_with_bypass":clean(max(0,finite-cost)/n)}}


def direct_small():
    eye=np.eye(2)
    pauli=[np.array(x,dtype=complex) for x in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]])]
    rows=[]
    for n in [2,3,4,5]:
        dim=2**n
        j2=np.zeros((dim,dim),complex)
        for s in pauli:
            total=sum(np.kron(np.kron(np.eye(2**i),s/2),np.eye(2**(n-1-i))) for i in range(n))
            j2+=total@total
        evals=np.linalg.eigvalsh(j2)/n
        lam=2.4
        _,logz=normalized(lam*evals)
        z=sum((t+1)*(math.comb(n,(n-t)//2)-(math.comb(n,(n-t)//2-1) if t<n else 0))
              *math.exp(lam*t*(t+2)/(4*n)) for t in range(n%2,n+1,2))
        assert np.isclose(logz,math.log(z))
        rows.append({"n":n,"logZ_at_2_4":clean(logz)})
    return rows


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    return {"full_matrix_crosscheck":direct_small(),"samples":[packet(n,q) for q in cfg["q_singlet"] for n in cfg["batch_sizes"]]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if p.parse_args().check:
        assert target.read_bytes()==data
        print("2548 main",hashlib.sha256(data).hexdigest()[:12])
    else:
        target.write_bytes(data)
