"""Independent native pulse, reference oscillator events, two generations and full return tests."""
import argparse
import json
from pathlib import Path

import numpy as np


I = np.eye(2,dtype=complex)
P = [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
E = np.array([I, *(1j*a for a in P)])
Q0 = np.array([1.,0.,0.,0.])


def pulse_word(word):
    actual, q = I, Q0
    for axis,angle in word:
        # Co-driven four-mode monitor; no unknown pulse is read from the payload.
        k = E[axis+1]
        gen = np.array([[np.trace(e.conj().T@k@f).real/2 for f in E] for e in E])
        assert np.linalg.norm(gen+gen.T)<1e-14
        q = np.cos(angle)*q+np.sin(angle)*(gen@q)
        actual = (np.cos(angle)*I+1j*np.sin(angle)*P[axis])@actual
    assert np.linalg.norm(actual-np.einsum("i,ijk->jk",q,E))<1e-13
    return actual,q


def first_crossing(value):
    lo,hi=0.,np.pi/20
    while value(hi)>0:
        lo,hi=hi,hi+np.pi/20
        assert hi<2
    for _ in range(48):
        middle=(lo+hi)/2
        if value(middle)>0:
            lo=middle
        else:
            hi=middle
    return (lo+hi)/2


def monitor(q,v,angle):
    c,h=np.cos(angle),np.sin(angle)
    summed=2*((c*q)*c+(h*v)*h)
    gen=np.zeros((5,5))
    gen[0,1:]=-summed
    gen[1:,0]=summed
    eigen,basis=np.linalg.eigh(1j*gen)
    def trajectory(t):
        return (basis @ (np.exp(-1j*t*eigen)*basis[0,:].conj())).real
    arrival=first_crossing(lambda t: trajectory(t)[0])
    pos=trajectory(arrival)
    speed=-(gen@pos)[0]
    stop=first_crossing(lambda t:speed*np.cos(t)-1)
    return pos[1:],stop,arrival


def rotation(t):
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])


def merge(u,v,angle,stop):
    d=len(u)
    code=np.zeros((2*d,2*d),complex)
    code[:d,:d]=u
    code[d:,d:]=v
    mixer=np.kron(rotation(angle),np.eye(d))
    work=np.kron(rotation(stop),mixer.T@code@mixer)
    reflection=np.eye(4*d)
    reflection[:d,:d]*=-1
    return -work@reflection@work.conj().T@reflection@work


def midpoint_from_relative(u,v):
    # SU(2) relative principal root, independent of the oscillator's equation.
    eigen,basis=np.linalg.eig(u.conj().T@v)
    return u @ basis @ np.diag(np.exp(.5j*np.angle(eigen))) @ np.linalg.inv(basis)


def run(spec):
    biggest=0.
    example=None
    events=[]
    count=0
    v,pv=pulse_word([(1,spec["second_axis_angle"])])
    for theta in spec["angles"]:
        u,pu=pulse_word([(0,theta)])
        for frac in spec["weight_clock_fractions"]:
            angle=np.pi*frac/2
            z,stop,arrival=monitor(pu,pv,angle)
            first=merge(u,v,angle,stop)
            wanted=(np.cos(angle)**2*u+np.sin(angle)**2*v)
            wanted/=np.linalg.norm(wanted,ord="fro")/np.sqrt(2)
            expected=np.zeros((8,2),complex)
            expected[:2]=wanted
            biggest=max(biggest,np.linalg.norm(first[:,:2]-expected,2),
                        np.linalg.norm(np.einsum("i,ijk->jk",z,E)-wanted,2))
            z2,stop2,arrival2=monitor(Q0,z,np.pi/4)
            joint=merge(np.eye(8),first,np.pi/4,stop2)
            target=midpoint_from_relative(I,wanted)
            expected2=np.zeros((32,2),complex)
            expected2[:2]=target
            biggest=max(biggest,np.linalg.norm(joint[:,:2]-expected2,2))
            assert np.linalg.norm(np.einsum("i,ijk->jk",z2,E)-target)<1e-12
            if frac==.5:
                assert np.linalg.norm(wanted-midpoint_from_relative(u,v))<1e-12
            if theta==spec["angles"][-1] and frac==.5:
                example={"theta":theta,"weight":.5,"first_crossing":round(arrival,9),
                         "attenuator_stop":round(stop,9),
                         "second_ready_cargo_probability":round(float(abs(target[0,0])**2),9)}
            events.extend([arrival,arrival2])
            count+=1
    # Verify order-sensitive calibration on separately prepared composite words as well.
    for word in [[(0,.13),(1,-.27),(2,.188)],[(2,.188),(1,-.27),(0,.13)]]:
        pulse_word(word)
    assert biggest<2e-12
    # Integer-use observables remain independent even on a tiny proper arc.
    # The analytic proof in the paper handles every n; here check the first four.
    probes=np.array([.015,.113,.198,.271,.357])
    table=np.cos(2*np.outer(probes,np.arange(5)))
    assert np.linalg.matrix_rank(table,tol=1e-13)==5
    return {"round":2708,"weighted_two_generation_full_isometries_checked":count,
            "max_error_below_2e-12":True,"time_window":list(np.round([min(events),max(events)],9)),
            "independent_reuse_observables_in_test":5,"noncollinear_example":example}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    report=run(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    target=folder/"results.json"
    if args.check:
        assert report==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("2708 monitor and two-generation outputs passed")
