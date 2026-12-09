"""Two-outcome relational reflections: algebra, reduced channel and coherent walk."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
SIGMA = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],dtype=complex)


def spin(n):
    j=(n-1)/2
    m=np.arange(n)-j
    plus=np.diag(np.sqrt((j-m[:-1])*(j+m[:-1]+1)),k=-1)
    return np.array([(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)])


def reflection(J, d):
    return (np.eye(2*J.shape[1]) + 2*sum(np.kron(s,g) for s,g in zip(SIGMA,J)))/d


def components(S):
    n=S.shape[0]//2
    T=S.reshape(2,n,2,n)
    return [np.einsum("ab,biaj->ij",s,T)/2 for s in [np.eye(2),*SIGMA]]


def spectrum_pairs(a,b):
    ja,jb=spin(a),spin(b)
    sa=reflection(ja,a)
    sb=reflection(jb,b)
    aa,*xa=components(sa)
    ab,*xb=components(sb)
    for i in range(3):
        c,d=xa[(i+1)%3],xa[(i+2)%3]
        assert np.allclose(c@d-d@c,2j/a*xa[i])
    assert np.allclose(aa,np.eye(a)/a) and np.allclose(ab,np.eye(b)/b)
    # A stored record gives the nonselective measurement on the rectangular block.
    reduced=(np.eye(a*b)+sum(np.kron(c,d.conj()) for c,d in zip([aa,*xa],[ab,*xb])))/2
    vals=np.linalg.eigvalsh(reduced)
    ls=np.arange(abs(a-b)/2,(a+b)/2)
    expected=[]
    for l in ls:
        value=(1+((a*a+b*b)/2-2*l*(l+1))/(a*b))/2
        expected.extend([value]*round(2*l+1))
    assert np.allclose(vals,sorted(expected),atol=2e-14)

    # Two actual spin spaces and a common qubit; no conjugation of an unknown input.
    L=np.array([np.kron(g,np.eye(b)) for g in ja])
    K=np.array([np.kron(np.eye(a),g) for g in jb])
    walk=reflection(L,a) @ (-reflection(K,b))
    assert np.linalg.norm(walk.conj().T@walk-np.eye(2*a*b))<1e-12
    cosines=np.linalg.eigvalsh((walk+walk.conj().T)/2)
    gap=abs(a-b)
    expected=[]
    phases=[]
    for p in range(min(a,b)+1):
        if p==0 and gap==0:
            continue
        mult=(2*p+gap) * (1 if p==0 or p==min(a,b) else 2)
        cos=1-2*p*(p+gap)/(a*b)
        phi=2*math.asin(math.sqrt(p*(p+gap)/(a*b)))
        expected.extend([cos]*mult)
        phases.append({"p":p,"absolute_eigenphase":phi,"multiplicity":mult})
    assert len(expected)==len(cosines) and np.allclose(sorted(expected),cosines,atol=2e-14)
    return {"dims":[a,b],"largest_record_retention":float(vals[-1]),
            "smallest_record_retention":float(vals[0]),"unitary_phases":phases}


def run():
    # A sharp binary read with a noncentral calibration on the material.
    p=CFG["schmidt_probability"]
    ket=np.array([math.sqrt(p),0,0,math.sqrt(1-p)])
    S=2*np.outer(ket,ket)-np.eye(4)
    a,*x=components(S)
    assert np.allclose(S@S,np.eye(4))
    defect=np.linalg.norm(a@x[0]-x[0]@a,ord=2)
    assert abs(defect-abs(2*p-1)*math.sqrt(p*(1-p)))<1e-14
    counts=[]
    for d in CFG["block_dimensions"]:
        diff=(1/d-1/(d+1))/2
        counts.append({"d":d,"unpolarized_plus_probability":(1+1/d)/2,
                       "neighboring_probability_gap":diff,
                       "sufficient_independent_uses":math.ceil(2*math.log(2/CFG["confidence_error"])/diff**2)})
    return {"pairs":[spectrum_pairs(a,b) for a,b in CFG["independent_blocks"]],
            "sharp_noncentral_commutator_norm":defect,"bias_discrimination":counts}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-12)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=run()
    if args.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        print("3539 binary reader, block update and coherent two-reflection spectrum checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
