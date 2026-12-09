"""Equal-angle sequential Pauli operations: same total resources, different tick ensembles."""
import argparse
from itertools import combinations
import json
from math import pi
from pathlib import Path

import numpy as np


PAULI=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]],complex),np.diag([1.,-1.])]
FOUR=np.array([[int(i in sub) for i in range(4)]
               for k in range(5) for sub in combinations(range(4),k)])


def cycle(delta, order):
    gates=[np.cos(delta)*np.eye(2)-1j*np.sin(delta)*PAULI[i] for i in order]
    U=gates[2]@gates[1]@gates[0]
    axis=np.array([(.5j*np.trace(op@U)).real for op in PAULI])
    assert np.linalg.norm(axis)>1e-7
    axis/=np.linalg.norm(axis)
    rho=(np.eye(2)+sum(n*s for n,s in zip(axis,PAULI)))/2
    np.testing.assert_allclose(U@rho@U.conj().T,rho,atol=1e-14)
    before=rho.copy()
    ps=[]
    for gate in gates:
        ps.append(float(rho[0,0].real))
        rho=gate@rho@gate.conj().T
    np.testing.assert_allclose(rho,before,atol=1e-14)
    p=np.array(ps); q=p*(1-p)
    assert abs(q.mean()-1/6)<2e-15
    w=np.array([a**FOUR.sum(1)*(1-a)**(4-FOUR.sum(1)) for a in p])
    angle=pi/4
    H=np.array([1,-1,0,0])
    P=np.array([1.,1,-1,-1])/2
    Q=np.array([0.,0,1,-1])/np.sqrt(2)
    curvature=(w@(((FOUR@P)**2-(FOUR@Q)**2)*np.cos(angle*(FOUR@H)/4)))/q.mean()
    predicted=18*(1-np.cos(angle/4))*np.var(q)
    assert abs(curvature.mean()-predicted)<2e-14
    probe=np.array([2.,-1,-1,0])
    Y=w@np.sin(angle*(FOUR@probe))
    imag_at_infinite=(np.linalg.det(np.diag((1-(1+1/np.sqrt(3))/2)
                                          +(1+1/np.sqrt(3))/2*np.exp(1j*angle*probe)))).imag
    return dict(delta=delta, order=order, p=p.tolist(), q_variance=float(np.var(q)),
                root_split_at_ticks=curvature.tolist(), mean_root_split=float(curvature.mean()),
                imag_full_loop=Y.tolist(), imag_mean=float(Y.mean()),
                ideal_imag=imag_at_infinite)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=[cycle(t,order) for t in (.02,.1,.25) for order in ([0,1,2],[2,1,0])]
    target=Path(__file__).with_name('independent_results.json')
    if args.check:
        old=json.loads(target.read_text(encoding='utf8'))
        assert len(old)==len(result)
        for x,y in zip(result,old):
            assert x.keys()==y.keys()
            for key in x:
                np.testing.assert_allclose(x[key],y[key],rtol=1e-10,atol=1e-13)
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
