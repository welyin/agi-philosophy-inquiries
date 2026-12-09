"""Two-site resource-word inventory and partner interference audit."""
import argparse
from collections import deque
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
TAU=2.3
HOP=.1
Q=64*2*math.pi/400
P=16*2*math.pi/400
P_INIT=P-2*Q
Q_UNIT=2*math.pi/400
READY=(4,2,-112,0)  # photon nums, mechanical momentum index 16-2*64, dock quanta
assert abs(READY[2]*Q_UNIT-P_INIT)<1e-15


def neighbors(word):
    i,j,a,b,stocks=word
    if (a,b)==(0,0):
        yield (1-i,j,0,0,stocks),-HOP
        yield (i,1-j,0,0,stocks),-HOP
    if i!=j:
        return
    nplus,nminus,p,d=stocks[i]
    for who,tag in enumerate((a,b)):
        possible=[tag] if tag!=2 else [0,1]
        for nu in possible:
            sign=1 if tag!=2 else -1
            if not 0<=d+sign<=1:
                continue
            photon=[nplus,nminus]
            amp=[.65,.55][nu]/math.sqrt(3)*math.sqrt(photon[nu]+(sign==-1))
            photon[nu]-=sign
            new=(photon[0],photon[1],p+sign*64*(1-2*nu),d+sign)
            assert new[2]+64*(new[0]-new[1]) == 16
            branches=list(stocks)
            branches[i]=new
            tags=[a,b]
            tags[who]=2 if sign==1 else nu
            yield (i,j,*tags,tuple(branches)),amp


def energy(word):
    *_,a,b,stocks=word
    return .12*((a==1)+(b==1))+sum((p*Q_UNIT)**2/200+(nplus+nminus+d)*10*Q+.7*d
                                 for nplus,nminus,p,d in stocks)


def encode(i,j,a,b):
    stocks=[READY,READY]
    if (a,b)!=(0,0):
        assert i==j
        plus=(a,b).count(0)
        minus=(a,b).count(1)
        stocks[i]=(2+plus,2+minus,16-64*(plus-minus),(a,b).count(2))
    return i,j,a,b,tuple(stocks)


def build():
    init=encode(0,0,0,0)
    queue=deque([init]); seen={init}
    while queue:
        word=queue.popleft()
        for new,_ in neighbors(word):
            if new not in seen:
                queue.append(new); seen.add(new)
    labels=[(i,j,0,0) for i,j in itertools.product(range(2),repeat=2)]
    labels += [(i,i,a,b) for i in range(2) for a,b in itertools.product(range(3),repeat=2)
               if (a,b)!=(0,0) and (a,b)!=(2,2)]
    encoded=[encode(*s) for s in labels]
    assert set(encoded)==seen
    h=np.zeros((len(labels),len(labels)))
    expected=np.zeros_like(h)
    for l,(word,s) in enumerate(zip(encoded,labels)):
        h[l,l]=energy(word)-energy(init)
        i,j,a,b=s
        n1,n2=(a,b).count(0),(a,b).count(1)
        expected[l,l]=((P-Q*(n1-n2))**2-P_INIT**2)/200+.12*n2+.7*(2-n1-n2)
        for other,val in neighbors(word):
            h[encoded.index(other),l]+=val
        if (a,b)==(0,0):
            for k in [(1-i,j,0,0),(i,1-j,0,0)]:
                expected[labels.index(k),l]=-HOP
        if i==j:
            for who,leg in enumerate((a,b)):
                if leg not in (0,1) or 2 in (a,b):
                    continue
                t=[a,b];t[who]=2
                k=labels.index((i,j,*t))
                expected[l,k]=expected[k,l]=[.65,.55][leg]/math.sqrt(3)*math.sqrt(2+(a,b).count(leg))
    assert np.linalg.norm(h-expected)<5e-14 and np.linalg.norm(h-h.T)<1e-14
    return labels,h,float(np.linalg.norm(h-expected,2))


def calculate():
    labs,h,res=build()
    idx=[i for i,x in enumerate(labs) if x[0]==0 and x[1]==0]
    block=h[np.ix_(idx,idx)]
    e,u=np.linalg.eigh(block)
    evolution=(u*np.exp(-1j*TAU*e))@u.T
    g=idx.index(labs.index((0,0,0,0)))
    flipped=idx.index(labs.index((0,0,1,1)))
    on=abs(evolution[:,g])**2
    assert abs(on[flipped]-.05355760753654)<1e-12
    assert np.linalg.norm(evolution.conj().T@evolution-np.eye(len(idx)))<1e-13
    # The A/B marker is an additional local history record, orthogonal after which-cell log.
    eta=.6*np.exp(1j*math.pi/3)
    proc={}
    for tag,eta_path in (("erased",1),("partially_distinguishable",.4),("which_cell_logged",0)):
        probe=[]
        for theta in (0,-math.pi/3,2*math.pi/3):
            # Independent four-dimensional pointer and partner wavefunctions.
            partner_a=np.array([1.,0.])
            partner_b=np.array([eta,.8])
            marker_a=np.array([1.,0.])
            marker_b=np.array([eta_path,math.sqrt(1-eta_path**2)])
            pos_a=np.kron(partner_a,marker_a)
            pos_b=np.kron(partner_b,marker_b)
            plus=np.linalg.norm(pos_a+np.exp(1j*theta)*pos_b)**2/4
            assert abs(plus-(1+np.real(np.exp(1j*theta)*eta*eta_path))/2)<1e-13
            probe.append(dict(phase=theta,echo_all_runs_plus=float(plus),
                             unselected_natural_g1_return_plus=float(plus*on[g])))
        proc[tag]=probe
    duplicate=1e-6
    return dict(cells=2,accessible_words=len(labs),intertwiner_operator_residual=res,
                common_photons_at_return=12,hard_unselected_g1_at_return_probability=float(on[g]),
                locked_g2g2_probability=float(on[flipped]),interferometers=proc,
                all_ready_failure_if_independent={str(n):-math.expm1(n*math.log1p(-duplicate)) for n in (25**3,50**3)},
                cell_fault_for_whole_50cubed_success_0p99=-math.expm1(math.log(.99)/50**3))


def check(actual,expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for k in actual:
            check(actual[k],expected[k])
    elif isinstance(actual,list):
        for x,y in zip(actual,expected):
            check(x,y)
    else:
        assert math.isclose(actual,expected,rel_tol=1e-11,abs_tol=2e-13),(actual,expected)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=cli.parse_args()
    data=calculate()
    path=HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        check(data,json.loads(path.read_bytes()))
        print("2945: explicit independent cell inventories, undetected return and partner interference OK")
