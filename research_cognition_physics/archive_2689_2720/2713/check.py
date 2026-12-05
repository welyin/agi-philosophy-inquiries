"""A three-call deterministic coordination on one and the same two-address cargo route."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

I = np.eye(2,dtype=complex)
X = np.array([[0,1],[1,0]],dtype=complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])
PAULI = (X,Y,Z)


def pulse(axis, angle):
    return np.cos(angle)*I - 1j*np.sin(angle)*axis


def letters(u, t):
    a = pulse(Z, t*np.pi/6)
    c = pulse(Y, t*np.pi/4)
    return (c.conj().T,u.conj().T,a,u,a.conj().T,a.conj().T,u,a,c)


def transform(u, t=1):
    v=I
    for item in letters(u,t):
        v=item @ v
    return v


def coords(u):
    return np.array([(-np.trace(p@u)/(2j)).real for p in PAULI])


def distance(u):
    return np.linalg.norm(coords(u))


def budget(u):
    return distance(u)+distance(transform(u))


def choi(u):
    return u.T.flatten()/np.sqrt(2)


def process():
    radius=1/162
    unknown=np.array([0.18j,0.49,0.82j,-0.21]); unknown/=np.linalg.norm(unknown)
    axes=[]
    for tup in product(range(-2,3),repeat=3):
        v=np.array(tup,dtype=float)
        if np.linalg.norm(v):
            axes.append(v/np.linalg.norm(v))
    cmax=tail=identity_error=partner_error=bell_error=0.
    accepted=total=0
    for angle in (0.0004,0.0013,0.0028,0.0045,radius):
        for v in axes:
            u=pulse(sum(t*p for t,p in zip(v,PAULI)),angle)
            fu=transform(u)
            ffu=transform(fu)
            delta=distance(u)
            ratio=distance(ffu)/delta
            assert ratio<=81*angle+1e-12
            tail=max(tail,ratio)
            total+=1
            if budget(u)<=np.sin(radius):
                accepted+=1
                assert budget(fu)<budget(u) and budget(fu)<=np.sin(radius)
                cmax=max(cmax,budget(fu)/budget(u))
            identity_error=max(identity_error,np.linalg.norm(transform(u,0)-u))
            for t in (0.0,0.31,0.68,1.0):
                actual=unknown.copy()
                for physical in letters(u,t):
                    actual=np.kron(physical,I)@actual
                a,c=pulse(Z,t*np.pi/6),pulse(Y,t*np.pi/4)
                intended=c@(a@u@a.conj().T)@(a.conj().T@u@a)@u.conj().T@c.conj().T
                partner_error=max(partner_error,np.linalg.norm(actual-np.kron(intended,I)@unknown))
            # Two neutral Bell projections compose three physical program tokens, all flags counted.
            e=choi(I); reflect=2*np.outer(e,e.conj())-np.eye(4)
            inverse_program=(reflect@choi(u)).reshape(2,2)
            a,c=pulse(Z,np.pi/6),pulse(Y,np.pi/4)
            first=choi(c@a@u@a.conj().T).reshape(2,2)
            second=choi(a.conj().T@u@a).reshape(2,2)
            third=c.conj()@inverse_program
            merged=third@(I/np.sqrt(2))@second@(I/np.sqrt(2))@first
            bell_error=max(bell_error,np.linalg.norm(merged.flatten()-choi(fu)/4))
    deriv=np.column_stack([(coords(transform(pulse(p,1e-6)))-coords(transform(pulse(p,-1e-6))))/2e-6 for p in PAULI])
    want=np.zeros((3,3));want[0,2]=1
    assert np.linalg.norm(deriv-want)<2e-10
    assert max(identity_error,partner_error,bell_error)<1e-12
    # On this axial ray the first step turns the perturbation rather than reducing the radial distance.
    axial=pulse(Z,radius/2)
    assert abs(distance(transform(axial))/distance(axial)-1)<1e-12
    assert abs(budget(transform(axial))/budget(axial)-0.5)<0.002
    return {"round":2713,"tested_directions_with_multiplicity":len(axes),"angle_cases":total,
            "accepted_in_compact_budget_neighborhood":accepted,"certified_angle_radians":radius,
            "max_two_step_to_initial_distance":round(tail,10),
            "maximum_actual_one_step_budget_ratio":round(cmax,10),"analytic_two_step_ratio_bound":0.5,
            "derivative_singular_values":np.linalg.svd(deriv,compute_uv=False).round(8).tolist(),
            "derivative_squared_norm_8dp":round(float(np.linalg.norm(deriv@deriv)),8),
            "axial_radius_ratio":round(float(distance(transform(axial))/distance(axial)),10),
            "one_call_source_counts":{"forward":2,"inverse":1},
            "three_ordinary_tokens_success_probability":0.0625,
            "max_partner_or_program_amplitude_error_12dp":round(max(identity_error,partner_error,bell_error),12)}


if __name__=="__main__":
    data=process()
    path=Path(__file__).with_name("results.json")
    if "--check" in sys.argv:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2713 PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
