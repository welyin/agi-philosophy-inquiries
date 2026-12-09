"""Integer charge and modular checks for the lifted five-phase ring."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def lattice_matrices(source):
    base=np.eye(4)-0.5*np.eye(4,k=1)-0.5*np.eye(4,k=-1)
    plus=np.array(source["left_fifth_coupling"],dtype=float)
    minus=np.array([float(Fraction(x)) for x in source["right_fifth_G_minus_B"]])
    cross=(plus+minus)/2
    G=np.zeros((5,5))
    G[:4,:4]=base
    G[4,:4]=G[:4,4]=cross
    G[4,4]=source["fifth_schur_complement"]+cross@np.linalg.solve(base,cross)
    B=np.zeros((5,5))
    B[:4,:4]=(np.eye(4,k=-1)-np.eye(4,k=1))/2
    B[4,:4]=(plus-minus)/2
    B[:4,4]=-B[4,:4]
    return G,B


def sectors():
    cosets=list(itertools.product(range(2),repeat=2))
    S=np.array([[(-1)**(a*d+b*c)/2 for c,d in cosets] for a,b in cosets])
    T=np.diag([(-1)**(a*b) for a,b in cosets])
    full=[]
    for j in range(1,4):
        coeff=np.eye(4)[0]+np.eye(4)[j]
        if np.allclose(S@coeff,coeff) and np.allclose(T@coeff,coeff):
            full.append(list(cosets[j]))
    assert full==[[0,1],[1,0]]
    return {"two_isotropic_extensions":full, "S_on_restricted_sector":list(S[:,0])}


def cover(s,G,B,source,length):
    D=np.diag([1,1,1,1,s])
    g,f=D.T@G@D,D.T@B@D
    # Schur bound w5^2*s^2*S<=1 first rules out every nonzero fifth winding.
    assert source["fifth_schur_complement"]*s*s>1
    left=right=0
    for i in range(4):
        for j in range(i,4):
            w=np.zeros(5);w[i:j+1]=1
            assert np.isclose(w@g@w,1)
            for sign in (1,-1):
                candidate=(f+sign*g)@w
                exact=np.max(np.abs(candidate-np.rint(candidate)))<1e-11
                if sign==1:
                    left+=2*int(exact)
                else:
                    right+=2*int(exact)
    w=np.array([0.,0.,0.,0.,1.])
    ell=(g-f)@w
    c=np.array([-2.,-4.,-6.,-3.,0.])
    phase=np.exp(2j*math.pi*((ell[0]+2*ell[1])/3+ell[3]/2+c@ell/6))
    assert abs(phase-(-1)**s)<1e-10
    # Solve the mixed root energy from the whole form, not only its Schur bound.
    w=np.eye(5)[2]
    ideal=(g+f)@w
    m=np.rint(ideal)
    negative=m-ideal
    hminus=float(negative@np.linalg.solve(g,negative))/4
    predicted=Fraction(s%2,32*s*s)
    assert abs(hminus-float(predicted))<1e-10
    shift=length*math.sin(math.pi/length)/math.pi
    assert (left==20)==(abs(phase-1)<1e-10)
    return {"cover_degree":s,"chiral_roots_left_right":[left,right],
            "odd_fifth_winding_center_phase_real":round(float(phase.real)),
            "mixed_root_opposite_weight":str(predicted),
            "dimension_mixed_root":str(1+2*predicted),
            "dressed_level_matched_energy":round(1+2*hminus+shift,10)}


def run(c):
    source=json.loads((HERE/c["source"]).read_bytes())
    G,B=lattice_matrices(source)
    data=sectors()
    data["covers"]=[cover(s,G,B,source,c["circumference"]) for s in c["covers"]]
    return data


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert json.loads((HERE/"results.json").read_bytes())==result
        print("3153 charge gluing and independently reconstructed finite energies OK")
    else:
        print(json.dumps(result,indent=2))
