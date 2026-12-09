"""One bounded Fourier controller compiles the joint read on a star of exchange bonds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def swap(count, i, j):
    dim=2**count
    labels=np.arange(dim).reshape([2]*count)
    perm=labels.swapaxes(i,j).ravel()
    return np.eye(dim)[perm]


def bonds(n):
    eye=np.eye(2**(n+1))
    swaps=[swap(n+1,0,i) for i in range(1,n+1)]
    return swaps,[2*p-eye for p in swaps]


def signed_labels(m):
    y=np.arange(m)
    return np.where(y<m//2,1.,-1.)


def core(n, m, rng):
    dim=2**n
    _,edges=bonds(n)
    k=sum(edges)
    raw,vec=np.linalg.eigh(k)
    ell=np.rint(raw).astype(int)
    assert max(abs(raw-ell))<2e-12
    target=np.where(ell>=0,1.,-1.)
    sharp=(vec*target)@vec.T
    bias=(sharp[:dim,:dim]+sharp[dim:,dim:])/2
    ferro=sum(np.eye(dim)-swap(n,i,j) for i in range(n) for j in range(i+1,n))
    e,v=np.linalg.eigh(ferro)
    cas=n*(n+2)/4-e
    predicted=(v*(1/np.sqrt(1+4*cas)))@v.T
    assert np.linalg.norm(bias-predicted)<5e-12
    assert abs(min(e[e>1e-8])-n)<1e-11
    # An arbitrary anti-correlated or entangled partner is carried by the trailing index.
    psi=rng.normal(size=(2*dim,2))+1j*rng.normal(size=(2*dim,2))
    psi/=np.linalg.norm(psi)
    phi=(vec.T@psi)[None,:,:]
    clock=np.arange(m)
    phase=np.exp(-2j*np.pi*np.outer(clock,raw)/m)
    pending=phase[:,:,None]*phi/math.sqrt(m)
    pointer=np.fft.ifft(pending,axis=0,norm="ortho")
    pointer*=signed_labels(m)[:,None,None]
    before_return=np.fft.fft(pointer,axis=0,norm="ortho")
    # Inverse conditional evolution via positive times and k -> -k mod M.
    returned=np.fft.ifft(phase[(-clock)%m,:,None]*before_return,axis=0,norm="ortho")
    assert np.linalg.norm(vec@returned[0]-sharp@psi)<5e-12
    assert np.linalg.norm(returned[1:])<5e-12
    other=CFG["alias_levels"]
    wrong=signed_labels(other)[ell%other]!=target
    return {"n":n,"K_eigenvalues_counts":[[int(x),int(sum(ell==x))] for x in np.unique(ell)],
            "max_spin_d":n+1,"ferromagnetic_gap_in_bond_units":round(min(e[e>1e-8])),
            "aliased_wrong_sign_dimension":int(wrong.sum()),
            "alias_changes_relative_phase":bool(wrong.any() and not wrong.all())}


def pulse_error(n, m, substeps):
    perm,edges=bonds(n)
    raw,vec=np.linalg.eigh(sum(edges))
    sign=(vec*np.where(raw>=-.000001,1.,-1.))@vec.T
    eye=np.eye(sign.shape[0])
    controlled=[]
    for j in range(int(math.log2(m))):
        eps=2*math.pi*2**j/(m*substeps)
        piece=eye
        for s in perm:
            piece=(np.exp(1j*eps)*(math.cos(2*eps)*eye-1j*math.sin(2*eps)*s))@piece
        controlled.append(np.linalg.matrix_power(piece,substeps))
    gates=[]
    for label in range(m):
        unit=eye
        for bit,g in enumerate(controlled):
            if (label>>bit)&1:
                unit=g@unit
        gates.append(unit)
    kraus=np.fft.ifft(np.array(gates),axis=0)
    weights=signed_labels(m)
    clean=sum(w*f.conj().T@f for w,f in zip(weights,kraus))
    completeness=sum(f.conj().T@f for f in kraus)
    assert np.linalg.norm(completeness-eye)<1e-11
    err2=max(np.linalg.eigvalsh(2*eye-clean.conj().T@sign-sign@clean))
    leak=1-min(np.linalg.svd(clean,compute_uv=False))**2
    bound=4*math.pi**2*(1-m**-2)/3*math.comb(n,2)*4*math.sqrt(3)/substeps
    return {"substeps_per_bit":substeps, "worst_joint_state_norm_error":math.sqrt(max(0,err2)),
            "worst_pointer_leak_probability":leak,"product_formula_bound":min(2,bound)}


def run():
    m=CFG["reference_levels"]
    assert m&(m-1)==0 and m//2>max(CFG["core_sizes"])+2
    rng=np.random.default_rng(CFG["seed"])
    rows=[core(n,m,rng) for n in CFG["core_sizes"]]
    tests=[pulse_error(CFG["product_core_size"],m,s) for s in CFG["substeps"]]
    assert all(a["worst_joint_state_norm_error"]>b["worst_joint_state_norm_error"]
               for a,b in zip(tests,tests[1:]))
    budget = 4*math.pi**2*(1-m**-2)/3 * math.comb(CFG["product_core_size"],2)*4*math.sqrt(3)
    return {"sufficient_substeps_for_target":math.ceil(budget/CFG["target_error"]), "full_cores":rows,"serial_exchange":tests,
            "two_pass_time_in_inverse_Omega":4*math.pi*(1-1/m),
            "core_sizes_for_5_and_8":[4,7]}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=1e-12,rel_tol=2e-7)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    output=HERE/"results.json"
    result=run()
    if ap.parse_args().check:
        assert close(result,json.loads(output.read_bytes()))
        print("3540 common exchange, clean Fourier control and finite pulse errors checked")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
