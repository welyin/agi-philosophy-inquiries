"""An autonomous three-site triangle, a quantized receiver rotor and a two-state drive."""
import json
import math
import sys
from pathlib import Path

import numpy as np


I3=np.eye(3)
N=np.diag([1.,0.,0.])
INERTIA=3.
EXCURSION=.32
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
VX=np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,0.]])
VZ=np.array([[0.,0.,-1.],[0.,0.,0.],[-1.,0.,0.]])
BARE=np.array([[.55,-.60,-.36],[-.60,-.25,-.48],[-.36,-.48,.10]])


def triangle(x,ell):
    rotor=np.zeros((3,3)) if ell is None else (ell*I3-N)@(ell*I3-N)/(2*INERTIA)
    return BARE+x*VX+rotor


def ground(x,ell):
    E,V=np.linalg.eigh(triangle(x,ell))
    return E[0],V[:,0]*np.sign(V[0,0])


def band_geometry(x,ell):
    h=triangle(x,ell)
    energy,t=np.linalg.eigh(h)
    ops=[-1j*(N@h-h@N),VX,VZ]
    columns=np.array([(t[:,1:].conj().T@(op@t[:,0]))/(energy[0]-energy[1:]) for op in ops]).T
    gram=columns.conj().T@columns
    metric=gram.real
    b=np.imag([gram[1,2],gram[2,0],gram[0,1]])
    assert np.linalg.eigvalsh(metric)[0]>1e-6
    np.testing.assert_allclose(b@metric@b,np.linalg.det(metric),rtol=3e-12)
    return metric,b,float(-2*gram[0,1].imag)


def endpoints(ell):
    plus,gp=ground(EXCURSION,ell)
    minus,gm=ground(-EXCURSION,ell)
    nodes,weights=np.polynomial.legendre.leggauss(40)
    impulse=-EXCURSION*sum(w*band_geometry(EXCURSION*x,ell)[2] for x,w in zip(nodes,weights))
    np.testing.assert_allclose(impulse,gp[0]**2-gm[0]**2,atol=3e-14)
    return plus,minus,gp,gm,float(impulse)


def sample(ell,rate,bias,c0):
    ep,em,gp,gm,target=endpoints(ell)
    overlap=float(gp@gm)
    matter=np.block([[BARE+EXCURSION*VX,np.zeros((3,3))],[np.zeros((3,3)),BARE-EXCURSION*VX]])
    rotor=np.kron(np.eye(2),(ell*I3-N)@(ell*I3-N)/(2*INERTIA))
    preload=np.kron(-bias*Z,I3)
    drive=np.kron(-rate*X/2,I3)
    H=matter+rotor+preload+drive
    electronic=np.kron(np.eye(2),N)
    momentum=ell*np.eye(6)-electronic
    torque=1j*(H@momentum-momentum@H)
    E,U=np.linalg.eigh(H)
    init=np.r_[gp,np.zeros(3)]
    ci=U.conj().T@init
    gap=ep-em-2*bias
    splitting=math.hypot(gap,rate*overlap)
    det=E[:,None]-E[None,:]
    torque_basis=U.conj().T@torque@U
    out=[]
    for fraction in [.5,1.]:
        t=2*math.pi*fraction/(rate*c0)
        psi=U@(np.exp(-1j*t*E)*ci)
        transfer=float(np.sum(abs(psi[3:])**2))
        predicted=(rate*overlap/splitting*math.sin(splitting*t/2))**2
        def change(op):
            return float((np.vdot(psi,op@psi)-np.vdot(init,op@init)).real)
        angular=change(momentum)
        integrated=t*np.exp(1j*det*t/2)*np.sinc(det*t/(2*math.pi))
        actual_integral=(ci.conj()@(integrated*torque_basis)@ci).real
        np.testing.assert_allclose(angular,actual_integral,atol=5e-14)
        np.testing.assert_allclose(angular,-change(electronic),atol=2e-14)
        ledger={key:change(op) for key,op in [("bare_matter_including_loading",matter),
                                               ("shaft_kinetic",rotor),("drive_preload",preload),
                                               ("drive_tunnelling",drive)]}
        assert abs(sum(ledger.values()))<4e-14
        dark=1-abs(gp@psi[:3])**2-abs(gm@psi[3:])**2
        certified=math.sqrt(max(0.,dark))+abs(transfer-predicted)*abs(target)
        assert abs(angular-target*predicted)<=certified+2e-14
        out.append({"time":t,"lower_drive_probability":transfer,"two_ground_prediction":predicted,
                    "out_of_two_ground_space":float(dark),"actual_shaft_impulse":angular,
                    "two_ground_shaft_prediction":target*predicted,"changes_in_energy":ledger,
                    "measurable_impulse_error_bound":certified,
                    "receipt_and_site0_probability":float(abs(psi[3])**2)})
    metric,b,curvature=band_geometry(0.,ell)
    return {"ell":ell,"drive_rate":rate,"ground_overlap":overlap,"bias_detuning":float(gap),
            "integral_of_curvature":target,"midpoint_metric_eigenvalues":np.linalg.eigvalsh(metric).tolist(),
            "midpoint_b":b.tolist(),"midpoint_F_Qx":curvature,"timed":out}


def compute():
    ep,em,gp,gm,_=endpoints(0)
    bias=(ep-em)/2
    c0=float(gp@gm)
    return {"inertia":INERTIA,"excursion":EXCURSION,"bias_coefficient_subtracted":float(bias),
            "frozen_shaft_curvature_integral":endpoints(None)[-1],
            "cases":[sample(l,r,bias,c0) for l,r in [(0,.08),(2,.08),(0,.24),(2,.24)]]}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=5e-12,rtol=5e-12))


if __name__=="__main__":
    out=Path(__file__).with_name("independent_results.json")
    d=compute()
    if "--check" in sys.argv:
        assert equal(d,json.loads(out.read_text(encoding="utf-8")))
        print("3638 independent OK: positive metric, finite curvature, integrated torque and autonomous work")
    else:
        out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
