"""Testing correlated descendants, a single recorded sample, and two local Bell checks."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def same(a, b):
    assert np.linalg.norm(a-b) < 1e-10


def rounded(x):
    return 0. if abs(x)<1e-10 else round(float(x), 9)


def records():
    maximum=Fraction(0)
    argmax=[]
    for k in range(1001):
        p=Fraction(k,1000)
        desired=[(1-p)**2,p*(1-p),p*(1-p),p*p]
        actual=[3*(1-p)/4,Fraction(1,8),Fraction(1,8),3*p/4]
        distance=sum(abs(x-y) for x,y in zip(desired,actual))/2
        if distance>maximum:
            maximum=distance
            argmax=[]
        if distance==maximum:
            argmax.append(k)
    assert maximum==Fraction(1,4) and argmax==[0,500,1000]
    return {"largest_grid_error":str(maximum),"worst_p_over_1000":argmax}


def hidden_coins():
    z=np.diag([1.,-1.])
    gates=[np.eye(2),z]
    dephase=sum(np.kron(g,g) for g in gates)/2
    # Reference built with independent coins, in a consistent Liouville order.
    product=sum(np.kron(np.kron(g,h),np.kron(g,h)) for g in gates for h in gates)/4
    assert dephase[1,1]==0.
    trials=[]
    for x in (0,1):
        for y in (0,1):
            joint=np.zeros((16,16))
            same_output=0.
            for a in (0,1):
                for b in (0,1):
                    c=(a,b)
                    g,h=gates[c[x]],gates[c[1-y]]
                    u=np.kron(g,h)
                    joint+=np.kron(u,u)/4
                    same_output+=float(c[x]==c[1-y])/4
            if x==y:
                same(joint,product)
            else:
                assert np.linalg.norm(joint-product,2)>.99
            trials.append([x,y,same_output])
    return trials


def memory():
    # A fixed hidden memory selects an exactly coherent correlated error
    # affecting the two outputs, with a rare component of the *preparation*.
    zz=np.diag([1.,-1.,-1.,1.])
    d=4
    theta=.16
    edge=np.cos(theta)*np.eye(d)+1j*np.sin(theta)*zz
    memory_weights=[.975,.025]
    controls=[np.eye(d),edge]
    mixed=np.zeros((d*d,d*d),complex)
    for p,u in zip(memory_weights,controls):
        v=u.ravel()/2
        mixed+=p*np.outer(v,v.conj())
    # Axis order of the Choi state: Aout,Bout,Aref,Bref.
    flipped=mixed.reshape((2,)*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
    bell=np.array([1.,0.,0.,1.])/math.sqrt(2)
    p=np.outer(bell,bell)
    marginal=[np.trace(flipped@np.kron(p,np.eye(4))).real,
              np.trace(flipped@np.kron(np.eye(4),p)).real]
    joint=np.trace(flipped@np.kron(p,p)).real
    failure=sum(1-v for v in marginal)
    assert 1-joint<=failure
    # Directly use collective failure for the tighter estimate, then compare
    # with the certificate from two separate local returns.
    eta=min(memory_weights)
    delta=math.sqrt(d*(1-joint)/eta)
    both=math.sqrt(d*failure/eta)
    actual=np.linalg.norm(edge-np.eye(d),2)
    assert actual <= 2*delta <= 2*both < 1.
    return {"smallest_memory_weight":eta,"local_Bell_returns":list(map(rounded,marginal)),
            "joint_Bell_return":rounded(joint),"worst_memory_isometry_error":rounded(actual),
            "full_bound_from_two_marginals":rounded(2*both)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(dict(single_sample=records(),setting_pairs_same_X_answers=hidden_coins(),
                          mixed_memory_certificate=memory()),indent=2)+"\n").encode("utf-8")
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2685 independent PASS",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
