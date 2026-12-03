"""All-state operator tests for a common shape record on the original singlet material."""
from argparse import ArgumentParser
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/"inputs.json").read_bytes())


def close(actual, expected):
    np.testing.assert_allclose(actual,expected,atol=4e-12,rtol=0)


def verify_record(old, n):
    basis=old["singlet_basis"](n)
    spins=old["local_spins"]([2]*n)
    dim=basis.shape[1]
    groups=[]
    for signs in combinations(range(n),n//2):
        if 0 not in signs:
            continue
        # Sign patterns differing by a global flip give the same unoriented grouping.
        key=sum(1<<(n-1-i) for i in signs)
        vec=basis[key,:].conj()
        dual=basis[2**n-1-key,:].conj()
        effect=np.outer(vec,vec.conj())+np.outer(dual,dual.conj())
        close(np.linalg.eigvalsh(effect),[0]*(dim-1)+[2/(n//2+1)])
        groups.append((set(signs),effect))
    close(sum(effect for _,effect in groups),np.eye(dim))
    pair_effects={}
    for i,j in combinations(range(n),2):
        corr=(4/3)*basis.conj().T @ sum(a@b for a,b in zip(spins[i],spins[j])) @ basis
        classical=sum((1 if ((i in group)==(j in group)) else -1)*effect for group,effect in groups)
        close(classical,corr)
        pair_effects[i,j]=(np.eye(dim)-3*corr)/4
        close(pair_effects[i,j]@pair_effects[i,j],pair_effects[i,j])
    return pair_effects,len(groups)


def check_instrument(contrasts, t):
    effects=[np.zeros((2,2),complex) for _ in range(3)]
    bell=np.eye(2).ravel()/np.sqrt(2)
    total=np.zeros((4,4),complex)
    for i,a in enumerate(contrasts):
        for sign in (-1,1):
            m=(np.eye(2)+sign*t*a)/6
            eigen_plus=(np.eye(2)+sign*a)/2
            eigen_minus=np.eye(2)-eigen_plus
            k=np.sqrt((1+t)/6)*eigen_plus+np.sqrt((1-t)/6)*eigen_minus
            close(k@k,m)
            state=np.kron(k,np.eye(2))@bell
            total+=np.outer(state,state.conj())
            for j in range(3):
                if sign*(1 if i==j else -1)==1:
                    effects[j]+=m
    error=max(np.linalg.norm(e-(a+np.eye(2))/2,ord=2) for e,a in zip(effects,contrasts))
    fidelity=np.vdot(bell,total@bell).real
    close(total.trace(),1)
    close(error,(1-2*t/3)/2)
    close(fidelity,(1+np.sqrt(max(0,1-t*t)))/2)
    return {"strength":round(t,3),"max_probability_error":round(float(error),11),
            "Bell_recovery_fidelity":round(float(fidelity),11)}


def run():
    old=runpy.run_path(str(HERE/SPEC["carrier"]))
    p4,k4=verify_record(old,4)
    p6,k6=verify_record(old,6)
    _,w,_,_=old["carrier"]()
    observables=[2*p4[0,j]-np.eye(2) for j in (1,2,3)]
    close(sum(observables),np.zeros((2,2)))
    for j in (1,2,3):
        close(w.conj().T@p6[0,j]@w,p4[0,j])
    for signs in product((-1,1),repeat=3):
        v=sum(s*a for s,a in zip(signs,observables))
        close(np.linalg.norm(v,ord=2),0 if len(set(signs))==1 else 2)
    frontier=[check_instrument(observables,m/10) for m in SPEC["weak_strength_numerators_over_10"]]
    return dict(physical_shape_pairs_checked=[len(p4),len(p6)],single_pointer_outcomes=[k4,k6],
                minimum_common_error="1/6",minimum_error_with_perfect_shape_recovery="1/2",
                frontier_examples=frontier)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    out=HERE/"results.json"
    if args.check:
        if json.loads(out.read_bytes())!=result:
            raise ValueError("Shape record or recovery evidence changed")
    else:
        with out.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    print("1829 PASS",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
