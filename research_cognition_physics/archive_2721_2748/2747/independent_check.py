"""Direct finite quantum checks for overlapping areas, recovery and actual replacement."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def partial(rho,axes):
    dims=[2]*3
    op=rho
    for i in sorted(set(range(3))-set(axes),reverse=True):
        mat=op.reshape(tuple(dims+dims))
        op=np.trace(mat,axis1=i,axis2=i+len(dims))
        dims.pop(i)
    return op.reshape(2**len(axes),2**len(axes))


def logh(r):
    vals,vec=np.linalg.eigh(r)
    return (vec*np.log(vals))@vec.conj().T


def ent(r):
    return -np.trace(r@logh(r)).real


def cmi(r):
    return ent(partial(r,(0,1)))+ent(partial(r,(1,2)))-ent(partial(r,(1,)))-ent(r)


def rel(r,t):
    return np.trace(r@(logh(r)-logh(t))).real


def state(rng,n):
    mat=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    prod=mat@mat.conj().T+.25*np.eye(n)
    return prod/np.trace(prod)


def dep_a(r):
    # r_ABC and independent tag U with original A marginal; explicitly swap A and U,
    # retaining the discarded old A as the remote fourth register.
    j=np.kron(r,partial(r,(0,)))
    w=j.reshape((2,)*8).transpose((3,1,2,0,7,5,6,4)).reshape(8,2,8,2)
    return np.trace(w,axis1=1,axis2=3)


def run():
    rng=np.random.default_rng(2747)
    t=np.zeros((8,8),dtype=complex)
    for b,pr in enumerate((.34,.66)):
        proj=np.diag(np.eye(2)[b])
        t+=pr*np.kron(np.kron(state(rng,2),proj),state(rng,2))
    assert abs(cmi(t))<1e-12
    assert ent(partial(t,(0,)))+ent(partial(t,(1,)))-ent(partial(t,(0,1)))>1e-4
    assert ent(partial(t,(1,)))+ent(partial(t,(2,)))-ent(partial(t,(1,2)))>1e-4
    diffs=[]; bounds=[]
    for _ in range(24):
        rho=state(rng,8)
        # Exact decomposition when the independently chosen reference is Markov.
        lhs=cmi(rho)
        rhs=rel(rho,t)+rel(partial(rho,(1,)),partial(t,(1,)))
        for axes in ((0,1),(1,2)):
            rhs-=rel(partial(rho,axes),partial(t,axes))
        assert abs(lhs-rhs)<1e-11 and lhs<=rel(rho,t)+1e-12
        repl=dep_a(rho)
        assert np.allclose(repl,np.kron(partial(rho,(0,)),partial(rho,(1,2))))
        for q in (.1,.5,.9):
            blended=(1-q)*rho+q*repl
            ratio=cmi(blended)/lhs
            assert -1e-11<=ratio<=1-q+1e-11
            bounds.append(ratio/(1-q))
        delta=rho-t
        for h in (1e-4,3e-5):
            assert abs(cmi(t+h*delta)-cmi(t-h*delta))<1e-9
        diffs.append(rel(rho,t)-lhs)
    # Strictly positive odd/even parity preferences share every two-site reduction.
    parity=np.array([(-1)**j.bit_count() for j in range(8)])
    def biased(c):
        return np.diag((1+c*parity)/8)
    even=biased(.7);flat=biased(0.);odd=biased(-.7)
    for axes in ((0,1),(0,2),(1,2)):
        assert np.allclose(partial(even,axes),partial(flat,axes))
        assert np.allclose(partial(even,axes),partial(odd,axes))
    assert abs(cmi(even)-cmi(odd))<1e-13
    assert abs(cmi(flat))<1e-13 and cmi(even)>.1
    return {"round":2747,"conditional_product_ref_cmi":round(float(cmi(t)),10),
            "least_random_relative_entropy_upper_bound_slack":round(float(min(diffs)),9),
            "greatest_observed_fraction_of_flag_bound":round(float(max(bounds)),9),
            "parity_contrast_flat_to_bias_CMI":round(float(cmi(even)-cmi(flat)),9),
            "opposite_bias_same_CMI":True}


def main():
    a=argparse.ArgumentParser();a.add_argument("--check",action="store_true")
    args=a.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2747 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
