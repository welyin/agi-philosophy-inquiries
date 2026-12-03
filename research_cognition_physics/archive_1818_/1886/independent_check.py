"""A common invariant finite quantum reference vs separately invariant program banks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(3)
PI = math.pi
RAYS = np.array([[1.,0,0],[1.,1,0],[0,1.,1]])
RAYS /= np.linalg.norm(RAYS,axis=1)[:,None]


def colour_permutations(n):
    dim=3**n
    data=np.eye(dim).reshape((3,)*n+(dim,))
    return np.stack([data.transpose((*p,n)).reshape(dim,dim)
                     for p in itertools.permutations(range(n))])


def colour_filter(indices):
    # Haar conditional expectation = HS projection onto permutation algebra.
    unit=np.ones(1)
    for i in indices:
        unit=np.kron(unit,RAYS[i])
    n=len(indices)
    perms=colour_permutations(n)
    basis=perms.reshape(len(perms),-1)
    gram=basis@basis.T
    inverse=np.linalg.pinv(gram,hermitian=True)
    state=(basis.T@inverse@(basis@np.outer(unit,unit).ravel())).reshape(3**n,3**n)
    values,vectors=np.linalg.eigh(state)
    assert min(values)>-1e-12 and np.isclose(np.trace(state),1)
    root=(vectors*np.sqrt(np.where(values>1e-12,values,0)))@vectors.T
    weights=inverse@(basis@root.ravel())
    real_kraus=np.einsum("p,pab->ab",weights,perms)
    assert np.max(abs(real_kraus@real_kraus.T-state))<1e-12
    lcu_sum=np.linalg.norm(weights,ord=1)
    prob=1/(3**n*lcu_sum**2)
    assert np.isclose(np.trace(real_kraus@real_kraus.T)/(lcu_sum**2*3**n),prob)
    return state,prob,lcu_sum


def actual_order(bank):
    dim=3**5
    eye=np.eye(dim).reshape((3,)*5+(dim,))
    def arm(order):
        operator=eye.astype(complex)
        for k in order:
            operator=(operator-1j*operator.swapaxes(0,k))/math.sqrt(2)
        return operator.reshape(dim,dim)
    ab=arm((1,2,3,4))
    ba=arm((3,4,1,2))
    rho=np.kron(I/3,bank)
    return np.vdot(ab@rho,ba)


def segment(index,theta,n):
    r=RAYS[index]
    p=np.outer(r,r)
    q=I-p
    a=math.cos(theta/n)**n
    return np.stack([np.exp(-1j*theta)*p+a*q]+[
        math.sqrt(max(0,1-a*a))*np.outer(r,s) for s in q.T])


def concatenate(first,second):
    return np.einsum("bij,ajk->abik",second,first).reshape(-1,3,3)


def pair_orders(n,angles):
    slots=[segment(index,angle,n) for index,angle in zip((0,1,1,2),angles)]
    a=concatenate(*slots[:2])
    b=concatenate(*slots[2:])
    z=np.vdot(b[:,None]@a[None,:],a[None,:]@b[:,None])/3
    ka=sum(abs(np.trace(k))**2 for k in a)
    kb=sum(abs(np.trace(k))**2 for k in b)
    dep_b=(kb-1)/8
    uncorrelated=dep_b+(1-dep_b)*ka/9
    return z,uncorrelated


def pair(z):
    return [round(float(z.real),10),round(float(z.imag),10)]


def calculate():
    inherited=json.loads((HERE.parent/"1881"/"results.json").read_bytes())
    assert inherited["prepared_colour_schmidt_rank"]==3
    list4=(0,1,1,2)
    shared,p,l1=colour_filter(list4)
    first,pa,_=colour_filter(list4[:2])
    second,pb,_=colour_filter(list4[2:])
    separate=np.kron(first,second)
    for state in [shared,separate]:
        rho=state.reshape(9,9,9,9)
        np.testing.assert_allclose(np.trace(rho,axis1=1,axis2=3),first,atol=2e-12)
        np.testing.assert_allclose(np.trace(rho,axis1=0,axis2=2),second,atol=2e-12)
    z,u=pair_orders(1,[PI/4]*4)
    assert np.allclose([actual_order(shared),actual_order(separate)],[z,u])
    assert np.isclose(z.imag,1/16)
    angles=[PI,PI,PI/2,PI]
    g=[I+(np.exp(-1j*t)-1)*np.outer(RAYS[i],RAYS[i]) for t,i in zip(angles,list4)]
    a,b=g[1]@g[0],g[3]@g[2]
    ideal=np.trace((b@a).conj().T@(a@b))/3
    assert np.isclose(ideal,-1j/3) and np.isclose(abs(np.trace(a))**2,1)
    assert np.isclose(abs(np.trace(b))**2,.5)
    rows=[]
    for n in (1,2,3,8,32,128,32768):
        joint,ind=pair_orders(n,angles)
        error=sum(math.sqrt(2*(1-math.cos(t/n)**n)) for t in angles)
        assert abs(joint-ideal)<=2*error+1e-8
        gamma=math.atan(1/math.sqrt(n))
        r=np.array([math.cos(gamma),math.sin(gamma),0.])
        disagree=(I-2*np.outer(RAYS[0],RAYS[0]))@(I-2*np.outer(r,r))
        assert np.isclose(np.linalg.norm(I-disagree,ord=2),2*math.sin(gamma))
        lower=math.cos(gamma)**n*math.sin(gamma)
        upper=math.sqrt(2*(1-math.cos(PI/n)**n))
        assert lower<=upper+1e-10
        rows.append({"copies_per_pulse":n,"joint_complex_order":pair(joint),"separate_real_order":round(ind,10),
                     "per_order_isometry_upper_for_fixed_frame":round(error,10),
                     "full_reflection_program_single_gate_lower_and_attained_error":[round(lower,10),round(upper,10)]})
    return {"ray_gram_determinant":round(float(np.linalg.det(RAYS@RAYS.T)),10),
            "four_pair_common_preparation_rate":round(p,10),
            "common_filter_sum_abs_coefficients":round(l1,10),
            "separate_joint_preparation_rate":round(pa*pb,10),
            "four_equal_quarter_pulses_common_order":pair(z),
            "four_equal_quarter_pulses_separate_order":pair(complex(u)),
            "ideal_common_order":pair(ideal),"ideal_independent_order":round(1/18,10),
            "common_case_haar_averaged_A_half_diamond_distance_to_any_fixed_unitary":round(8/9,10),
            "three_ray_longer_pulse_examples":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    dest=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=json.loads(dest.read_bytes()):
            raise SystemExit("1886 invariant matter review differs")
        print("1886 independent",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
