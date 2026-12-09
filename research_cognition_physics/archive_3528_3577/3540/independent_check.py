"""Four real spins on a star, finite signed phase meter and optional cyclic SWAP refocusing."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
M=32
DIM=16


def swap(i,j):
    result=np.zeros((DIM,DIM))
    for a in range(DIM):
        b=[int(v) for v in f"{a:04b}"]
        b[i],b[j]=b[j],b[i]
        dest=sum(x*2**(3-k) for k,x in enumerate(b))
        result[dest,a]=1
    return result


def prepared():
    # 0=up, spins ordered central, 1, 2, 3. Central up, core highest weight j=1/2.
    eye=np.eye(DIM)
    a=(eye[:,2]-eye[:,4])/math.sqrt(2)
    b=(2*eye[:,1]-eye[:,2]-eye[:,4])/math.sqrt(6)
    return np.column_stack([a,b])


def decompose(h):
    v,u=np.linalg.eigh(h)
    def evolve(t):
        return (u*np.exp(1j*v*t))@u.conj().T
    return v,u,evolve


def diagnostics(controlled,states):
    # DFT maps the phase e^(2 pi i n lambda/M) to bins m. Sum to a clean ancilla after inverse.
    bins=np.fft.fft(controlled,axis=0)/M
    signs=np.where(np.fft.fftfreq(M)>=0,1.,-1.)
    gram=bins.conj().transpose(0,2,1)@bins
    np.testing.assert_allclose(gram.sum(axis=0),np.eye(DIM),atol=2e-13)
    clean=np.einsum("m,mij->ij",signs,gram)
    target=states.conj().T@clean@states
    clean_prob=np.mean(np.sum(abs(clean@states)**2,axis=0))
    correct_amp=float(np.trace(target).real/2)
    probabilities=np.sum(abs(bins@states)**2,axis=1)
    return dict(wrong_bin_a=float(probabilities[signs<0,0].sum()),
                wrong_bin_b=float(probabilities[signs<0,1].sum()),
                raw_pointer_total_variation=float(.5*np.sum(abs(probabilities[:,0]-probabilities[:,1]))),
                clean_pointer_probability=float(clean_prob),
                full_Bell_and_pointer_fidelity=correct_amp**2,
                conditional_Bell_fidelity_at_clean=correct_amp**2/clean_prob,
                clean_memory_offdiagonal=float(abs(target[0,1])))


def calc():
    ops=np.stack([2*swap(0,j)-np.eye(DIM) for j in [1,2,3]])
    nominal=ops.sum(axis=0)
    states=prepared()
    np.testing.assert_allclose(nominal@states,states,atol=1e-14)
    basis=np.eye(DIM)
    third=(3*basis[:,8]-basis[:,4]-basis[:,2]-basis[:,1])/math.sqrt(12)
    block=np.column_stack((states,third))
    exact=np.array([[0,-2/math.sqrt(3),-4*math.sqrt(2/3)],
                    [-2/math.sqrt(3),0,0],[-4*math.sqrt(2/3),0,0]])
    np.testing.assert_allclose((ops[0]-ops[1])@block,block@exact,atol=2e-15)
    values,mult=np.unique(np.round(np.linalg.eigvalsh(nominal),8),return_counts=True)
    t=2*math.pi*np.arange(M)/M
    result=[]
    echo=[]
    for eps in (0.,.05,.15,.30):
        strengths=np.array([1+eps,1-eps,1.])
        h=np.einsum("e,eij->ij",strengths,ops)
        eig,vec,step=decompose(h)
        negative=vec[:,eig<0]@vec[:,eig<0].T
        ideal_wrong=np.diag(states.T@negative@states)
        row=diagnostics(np.stack([step(s) for s in t]),states)
        row.update(eps=eps,infinite_resolution_wrong_a=ideal_wrong[0],
                   infinite_resolution_wrong_b=ideal_wrong[1])
        result.append(row)
        if eps!=.15:
            continue
        other=[np.einsum("e,eij->ij",np.roll(strengths,k),ops) for k in range(3)]
        np.testing.assert_allclose(sum(other)/3,nominal,atol=1e-14)
        f,g,hstep=[decompose(x)[2] for x in other]
        for cycles in (1,4,12):
            controlled=[]
            for s in t:
                delta=s/(3*cycles)
                a,b,c=f(delta/2),g(delta/2),hstep(delta)
                controlled.append(np.linalg.matrix_power(a@b@c@b@a,cycles))
            r=diagnostics(np.stack(controlled),states)
            r["cycles"]=cycles
            echo.append(r)
    assert echo[-1]["full_Bell_and_pointer_fidelity"]>echo[0]["full_Bell_and_pointer_fidelity"]
    return dict(M=M,nominal_spectrum=dict(values=values.tolist(),multiplicities=mult.tolist()),
                perturbed=result,cyclic_refocusing_eps_015=echo)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-13),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    answer=calc()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(answer,json.loads(path.read_text(encoding="utf8")))
        print("3540: finite meter, spectator Bell memory and cyclic SWAP recovery verified")
    else:
        path.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf8")
