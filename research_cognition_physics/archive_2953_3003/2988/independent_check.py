"""Twelve physical spin positions, genuine adjacent exchange gates, and two occupied inputs."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
H=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]).T/2
P=np.eye(4)-np.ones((4,4))/4
PI=math.pi


def states(n):
    return [sum(1<<i for i in row) for row in itertools.combinations(range(12),n)]


def local_gates(basis,psi,word):
    idx={b:j for j,b in enumerate(basis)}
    for i,j,theta in word:
        assert abs(j-i)==1
        root=(1+np.exp(1j*theta))/2
        hop=(1-np.exp(1j*theta))/2
        out=psi.copy()
        for row,b in enumerate(basis):
            if b&(1<<i) and not b&(1<<j):
                other=idx[b^(1<<i)^(1<<j)]
                out[row]=root*psi[row]+hop*psi[other]
                out[other]=root*psi[other]+hop*psi[row]
        psi=out
    return psi


def matched(start,theta):
    order=list(range(8))
    swaps=[]
    for dst,token in enumerate([0,4,1,5,2,6,3,7]):
        src=order.index(token)
        for k in range(src-1,dst-1,-1):
            swaps.append((start+k,start+k+1,PI))
            order[k],order[k+1]=order[k+1],order[k]
    assert len(swaps)==6
    return swaps+[(start+2*k,start+2*k+1,theta) for k in range(4)]+swaps[::-1]


def near(i,j,t):
    before=[(k,k+1,PI) for k in range(j-1,i,-1)]
    return before+[(i,i+1,t)]+before[::-1]


def one():
    basis=states(1)
    src=np.zeros((12,3),complex)
    src[:4]=H
    first=local_gates(basis,src,matched(0,PI/2))
    z=near(4,6,4*PI/3)+near(5,7,4*PI/3)+near(4,7,2*PI/3)+near(5,6,2*PI/3)
    position=np.arange(12)
    intermediate=local_gates(basis,first,z)
    intermediate[(position>=4)&(position<8)]*=-1j
    second=local_gates(basis,intermediate,matched(0,PI/3))
    final=local_gates(basis,second,matched(4,PI))
    positive=final[8:]
    effect=positive.conj().T@positive
    np.testing.assert_allclose(effect,np.diag([.5,.875,.125]),atol=6e-14)
    # Suppress only A/L coherence at the hold, retaining its true population and spin partners.
    probabilities=np.zeros(3)
    for flag in (False,True):
        branch=intermediate.copy()
        branch[(position>=4)!=(flag)]=0
        branch=local_gates(basis,branch,matched(0,PI/3)+matched(4,PI))
        probabilities+=np.linalg.norm(branch[8:],axis=0)**2
    np.testing.assert_allclose(probabilities,.5,atol=8e-14)
    return dict(P_link_first=np.linalg.norm(first[4:8],axis=0)**2,T_gate_effect=np.diag(effect).real,
                stopped_path_result=probabilities,mean_hold_energy=(1/8)*np.linalg.norm(first[4:8],axis=0)**2)


def dual(M):
    basis=states(2)
    idx={b:j for j,b in enumerate(basis)}
    src=np.zeros(len(basis),complex)
    for i,j in itertools.product(range(4),repeat=2):
        src[idx[(1<<i)|(1<<(4+j))]]=M[i,j]
    out=local_gates(basis,src,matched(0,PI/2))
    middle=np.array([[out[idx[(1<<i)|(1<<(4+j))]] for j in range(4)] for i in range(4)])
    predicted=.5j*(M-M.T)+np.diag(np.diag(M))
    np.testing.assert_allclose(middle,predicted,atol=8e-14)
    number=np.array([(b&15).bit_count() for b in basis])
    pA2=np.linalg.norm(out[number==2])**2
    pL2=np.linalg.norm(out[number==0])**2
    p11=np.linalg.norm(middle)**2
    both=np.linalg.norm(P@middle@P)**2
    dip=np.diag(M)
    tail=.5*np.vdot(dip,dip).real-abs(sum(dip))**2/16
    np.testing.assert_allclose(p11-both,tail,atol=5e-14)
    return dict(one_each=p11,one_each_but_outside_code=tail,two_at_A=pA2,two_at_L=pL2,
                intact_joint_code_probability=both,
                original_spin_state_overlap_squared=abs(np.vdot(M,middle))**2)


def compute():
    shape1=np.array([1,-1,0,0])/math.sqrt(2)
    shape2=np.array([0,0,1,-1])/math.sqrt(2)
    m=np.outer(H[:,0],H[:,1])
    single=one()
    single={k:list(v) for k,v in single.items()}
    two={name:dual(mat) for name,mat in
        (("identical_h1",np.outer(H[:,0],H[:,0])),("orthogonal_h1_h2",m),
         ("orthogonal_disjoint",np.outer(shape1,shape2)),("antisymmetric",(m-m.T)/math.sqrt(2)))}
    expected=[.25,.75,.5,1.]
    np.testing.assert_allclose([v["one_each"] for v in two.values()],expected,atol=5e-14)
    # For two independent maximally entangled input partners count the entire projection,
    # not only a convenient preparation within the product ensemble.
    full=[dual(np.outer(x,y)) for x in H.T for y in H.T]
    independent={key:sum(row[key] for row in full)/9 for key in
                 ("one_each","one_each_but_outside_code","intact_joint_code_probability","two_at_A","two_at_L")}
    return dict(single=single,dual=two,independent_partners=independent)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=5e-13,atol=3e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    nums=compute()
    if p.parse_args().check:
        compare(nums,json.loads(path.read_text(encoding="utf8")))
        print("2988 twelve-spin routes, charge/partner references and two-occupied-port test OK")
    else:
        path.write_text(json.dumps(nums,indent=2)+"\n",encoding="utf8")
