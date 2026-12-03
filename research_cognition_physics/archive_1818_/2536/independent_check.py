"""Covariant-lab verification including the environment of a named weak contact."""
from hashlib import sha256
from itertools import product
from math import comb, sqrt
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"
I=np.eye(2,dtype=complex)
P=[I,np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]],complex),np.diag([1,-1])]
OPS=[np.kron(a,b) for a,b in product(P,repeat=2)]
C0=32/135
C1=16/405


def do_pair(a, state, n, pair):
    order=list(pair)+[i for i in range(n) if i not in pair]
    two=state.reshape([2]*n).transpose(order).reshape(4,-1)
    return (a@two).reshape([2]*n).transpose(np.argsort(order)).reshape(-1)


def dimers(edges):
    singlet=np.array([[0,1],[-1,0]])/sqrt(2)
    return np.array([np.prod([singlet[bits[i],bits[j]] for i,j in edges])
                     for bits in product(range(2),repeat=4)])


def vectors(a,b):
    return sum((np.kron(np.eye(2**i),np.kron(a,np.eye(2**(b-i-1)))) for i in range(b)))


def setup():
    d=[np.array([int(x.bit_count()==k)/sqrt(comb(3,k)) for x in range(8)])
       for k in range(4)]
    source=sum((-1)**i*np.kron(d[i],d[3-i]) for i in range(4))/2
    j2=sum(h@h for h in [vectors(a,6)/2 for a in P[1:]])
    es,us=np.linalg.eigh(j2)
    sing6=us[:,abs(es)<1e-10]
    local=np.eye(8)-sum(np.outer(x,x) for x in d)
    both=np.kron(local,local)
    covers=[dimers(e) for e in [[(0,2),(1,3)],[(0,3),(1,2)],[(0,1),(2,3)]]]
    project4=sum(np.outer(x,x) for x in covers)*2/3
    assert np.allclose(project4@project4, project4) and np.isclose(np.trace(project4),2)
    vector_ops=[(np.kron(P[j],P[k])-np.kron(P[k],P[j]))/sqrt(2)
                for j,k in [(2,3),(3,1),(1,2)]]
    assert np.allclose([[np.trace(x.conj().T@y)/4 for y in vector_ops] for x in vector_ops],np.eye(3))
    return source,both,sing6,covers,project4,vector_ops


def run(ks,model):
    source,both,sing6,covers,pzero,vec=model
    m=q=k=v=local=full=0.
    pair_counts=np.zeros(3)
    for a in ks:
        ch=do_pair(a,covers[0].astype(complex),4,(0,1))
        m+=np.vdot(ch,ch).real
        q+=np.vdot(ch,pzero@ch).real
        vals=np.array([abs(z.conj()@ch)**2 for z in covers])
        pair_counts+=vals
        k+=vals[0]
        v+=sum(abs(np.trace(w.conj().T@a)/4)**2 for w in vec)
        hit=both@do_pair(a,source,6,(0,3))
        local+=np.vdot(hit,hit).real/5
        sing=sing6.conj().T@hit
        full+=np.vdot(sing,sing).real/5
    assert np.isclose(q,2*sum(pair_counts)/3)
    assert np.isclose(full,C0*(q-k))
    assert np.isclose(local,full+C1*v)
    return {key:round(float(value),12) for key,value in
            {"m":m,"q_total_four_singlet":q,"k_original":k,"w_cross":v,
             "crossed_original_pairs":pair_counts[1],"same_sign_pairs":pair_counts[2],
             "six_full_zero_and_doublets":full,"six_only_local_doublets":local,
             "scalar_only_formula_without_q":C0*(m-k)}.items()}


def compute():
    model=setup()
    scalar_gram=np.zeros((16,16),complex)
    cross_gram=np.zeros_like(scalar_gram)
    full_rows=[]
    local_rows=[]
    source,both,sing6,covers,pzero,vec=model
    for op in OPS:
        out=both@do_pair(op,source,6,(0,3))/sqrt(5)
        full_rows.append(sing6.conj().T@out)
        local_rows.append(out)
    choi=np.column_stack([do_pair(op,covers[0],4,(0,1)) for op in OPS])
    scalar_gram=choi.conj().T@(pzero-np.outer(covers[0],covers[0]))@choi
    coords=np.array([[np.trace(w.conj().T@op)/4 for op in OPS] for w in vec])
    cross_gram=coords.conj().T@coords
    full_cols=np.column_stack(full_rows)
    local_cols=np.column_stack(local_rows)
    assert np.linalg.norm(full_cols.conj().T@full_cols-C0*scalar_gram)<1e-12
    assert np.linalg.norm(local_cols.conj().T@local_cols-C0*scalar_gram-C1*cross_gram)<1e-12
    oneleaf=[np.kron(w,I)/sqrt(6) for w in P[1:]]
    cross=[w/sqrt(6) for w in vec]
    for ops in (oneleaf,cross):
        effect=sum(a.conj().T@a for a in ops)
        assert np.linalg.eigvalsh(effect).max()<1+1e-14
    return {"round":2536,
            "one_leaf_true_singlet_bath_swap":run([np.kron(w,I)/2 for w in P],model),
            "both_leaves_swap_with_fresh_singlets":run([a/4 for a in OPS],model),
            "equal_m_q_k_first_vector_subchannel":run(oneleaf,model),
            "equal_m_q_k_cross_vector_subchannel":run(cross,model),
            "complete_16_by_16_response_gram_check":True,
            "nonzero_local_response_eigenvalues":
            [round(float(v),12) for v in np.linalg.eigvalsh(local_cols.conj().T@local_cols) if v>1e-12]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    verify=p.parse_args().check
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    if verify:
        if OUT.read_text(encoding="utf-8")!=data:
            raise SystemExit("2536 independent data mismatch")
    else:
        OUT.write_text(data,encoding="utf-8")
    print("2536 independent",sha256(data.encode()).hexdigest()[:12])

