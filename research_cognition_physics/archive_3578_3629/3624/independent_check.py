"""Coincident full ground-state loop geometry, opposite finite-frequency loads."""
import json
import math
import sys
from pathlib import Path

import numpy as np


DELTA=np.array([1.,3.,2.])
RATIO=np.array([.25,.25,.125])
V=DELTA*RATIO
ETA=np.array([[1.,-1.,1.],[-1.,1.,1.]])
OMEGA=.6
T=10*math.pi


def transverse(w):
    return 2*ETA @ (V*V/(DELTA**2-w*w))


def clamp_modes():
    mass=10.
    def diagonal(w):
        return float(np.sum(2*DELTA*V**2/(DELTA**2-w*w)))
    spring=mass*OMEGA**2+diagonal(OMEGA)
    roots=[]
    for material in range(2):
        row=[]
        for handedness in [1,-1]:
            def inverse(w):
                return spring-mass*w*w-diagonal(w)+handedness*w*transverse(w)[material]
            lo,hi=.55,.65
            assert inverse(lo)>0>inverse(hi)
            for _ in range(60):
                mid=(lo+hi)/2
                if inverse(mid)>0: lo=mid
                else: hi=mid
            row.append((lo+hi)/2)
        roots.append(row)
    assert roots[0][0]>roots[0][1] and roots[1][0]<roots[1][1]
    return {"mass_per_copy":mass,"spring_per_copy":spring,
            "static_restoring_per_copy":spring-diagonal(0.),"poles_plus_minus":roots}


def loop(radius,steps):
    closed=[]
    probabilities=[]
    for signs in ETA:
        states=[]
        for ell in range(steps):
            t=2*math.pi*ell/steps
            qx,qy=radius*math.cos(t),radius*math.sin(t)
            vectors=[]
            for gap,v,sign in zip(DELTA,V,signs):
                c=v*(qx-1j*sign*qy)
                H=np.array([[0,c],[c.conjugate(),gap]])
                vectors.append(np.linalg.eigh(H)[1][:,0])
            states.append(np.kron(vectors[0],np.kron(vectors[1],vectors[2])))
        # Physical closed projection amplitude, product <next|previous>.
        amplitudes=[np.vdot(states[(i+1)%steps],s) for i,s in enumerate(states)]
        z=np.prod(amplitudes)
        closed.append(float(np.angle(z)))
        probabilities.append(float(abs(z)**2))
    np.testing.assert_allclose(closed[0],closed[1],atol=2e-14)
    np.testing.assert_allclose(probabilities[0],probabilities[1],atol=2e-14)
    return {"vertices":steps,"radius":radius,"closed_phase":closed,
            "all_projectors_succeeded":probabilities}


def pulse(amplitude,steps):
    dt=T/steps
    # Initially each actual two-level matter part is in its ground orbital.
    a=np.ones(3,complex)
    b=np.zeros(3,complex)
    summed=np.zeros(3)
    work=0.
    prev=0.
    for i in range(steps):
        tm=(i+.5)*dt
        q=amplitude*math.sin(OMEGA*tm)
        dx=V*q
        dz=-DELTA/2
        mag=np.hypot(dx,dz)
        work+=float(np.sum(2*V*(a.conj()*b).real))*(q-prev)
        prev=q
        c=np.cos(mag*dt/2)
        s=-1j*np.sin(mag*dt/2)/mag
        # Overall phase exp(-i Δ dt/2) cancels from all readings.
        ah=(c+s*dz)*a+s*dx*b
        bh=s*dx*a+(c-s*dz)*b
        summed+=(-2*V*(ah.conj()*bh).imag)*math.cos(OMEGA*tm)*dt
        a,b=(c+s*dz)*ah+s*dx*bh,s*dx*ah+(c-s*dz)*bh
    work-=float(np.sum(2*V*(a.conj()*b).real))*prev
    energy=float(DELTA @ abs(b)**2)
    np.testing.assert_allclose(work,energy,atol=7e-12)
    np.testing.assert_allclose(abs(a)**2+abs(b)**2,np.ones(3),atol=5e-12)
    return {"x_amplitude":amplitude,"signed_y_force_lockin_B":(2*ETA@summed/(amplitude*OMEGA*T)).tolist(),
            "final_excited_probabilities":(abs(b)**2).tolist(),"work":energy}


def compute():
    left,right=0.,.8
    for _ in range(60):
        midpoint=(left+right)/2
        if transverse(midpoint)[1]>0: left=midpoint
        else: right=midpoint
    pulses=[pulse(a,4096) for a in [.0025,.025,.1,.2]]
    coarse=pulse(.2,2048)
    error=np.max(abs(np.array(coarse["signed_y_force_lockin_B"])-pulses[-1]["signed_y_force_lockin_B"]))
    assert error<1e-5
    assert np.max(abs(np.array(pulses[0]["signed_y_force_lockin_B"])-transverse(OMEGA)))<3e-5
    assert all(p["signed_y_force_lockin_B"][0]>0>p["signed_y_force_lockin_B"][1] for p in pulses)
    return {"Delta":DELTA.tolist(),"v":V.tolist(),"chiralities":ETA.tolist(),"drive_omega":OMEGA,
            "time":T,"zero_B_for_second":(left+right)/2,
            "linear_transverse":[{"omega":w,"B_yx":transverse(w).tolist()} for w in [0.,.3,.6,.8]],
            "finite_closed_ground_projections":[loop(.45,12),loop(.8,24)],"linear_support":clamp_modes(),
            "finite_pulses":pulses,"coarse_vs_fine_lockin_error_at_0_2":float(error)}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=5e-12,rtol=5e-12))


if __name__=="__main__":
    data=compute()
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3624 independent OK: ground loops, signed finite pulse, and return work")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
