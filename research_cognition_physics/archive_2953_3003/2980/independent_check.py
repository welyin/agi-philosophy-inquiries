"""4D great-circle transport, its spin lift, coherent ordering and material alternatives."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2,dtype=complex)
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
X,Y,Z = np.eye(3)
N = np.eye(4)[3]
ANALYSER = math.pi/3


def spin(axis,angle):
    return math.cos(angle/2)*I - 1j*math.sin(angle/2)*np.einsum("i,ijk->jk",axis,PAULI)


def planar_rotation(a,b):
    v = np.outer(b,a)-np.outer(a,b)
    return np.eye(4)+v+v@v/(1+a@b)


def triangle(u,t,angle,eta):
    n=np.cross(u,t)
    points=[N,np.r_[u,0.],np.r_[math.cos(angle)*u+math.sin(angle)*t,0.],N]
    ambient=np.eye(4)
    extra=I.copy()
    developed=[]
    for a,b in zip(points[:-1],points[1:]):
        arc=math.acos(a@b)
        tangent=(b-(a@b)*a)/math.sin(arc)
        initial=(ambient.T@tangent)[:3]
        developed.append(initial)
        extra=spin(initial,eta*arc)@extra
        ambient=planar_rotation(a,b)@ambient
    np.testing.assert_allclose(developed,[u,t,-u],atol=1.e-13)
    proj=ambient[:3,:3]
    holonomy=spin(n,angle)
    for j in range(3):
        expected=spin(proj[:,j],math.pi)
        measured=holonomy@spin(np.eye(3)[j],math.pi)@holonomy.conj().T
        np.testing.assert_allclose(measured,expected,atol=5e-14)
    return holonomy@extra


def read(H,phase=0.,rho=None):
    if rho is None:
        rho=I/2
    kp=(H+np.exp(1j*phase)*H.conj().T)/2
    return float(np.trace(kp@rho@kp.conj().T).real)


def compute():
    data={}
    for radius in (2.,4.):
        scalar=6/radius**2
        for twist in (0.,1/3):
            eta=twist*scalar*radius
            rx=triangle(Y,Z,math.pi/3,eta)
            ry=triangle(Z,X,math.pi/2,eta)
            rz=spin(Z,ANALYSER)
            witness={"carried_spin_X_trace":float(np.trace(rx).real),
                     "carried_spin_Y_trace":float(np.trace(ry).real)}
            for order,word in (("XY",rz@ry@rx),("YX",rz@rx@ry)):
                plus=read(word)
                minus=1-plus
                hminus=(word-word.conj().T)/2
                np.testing.assert_allclose(hminus@hminus,-minus*I,atol=1e-14)
                # A common analysis pulse at the END of BOTH individual arms changes neither ticket.
                subword=rz.conj().T@word
                wrong=rz@(subword+subword.conj().T)/2
                phase=(2*math.pi/3)*scalar
                density=(I+PAULI[2])/2
                witness[order]=dict(plus=plus,minus=minus,
                    common_terminal_analyser=float(np.trace(wrong@wrong.conj().T).real/2),
                    incomplete_after_16=minus*plus**15,
                    mean_attempts_capped_16=2-plus**15,
                    pointer_curvature_phase=phase,
                    curved_reference_unpolarized=read(word,phase),
                    curved_reference_z_up=read(word,phase,density),
                    curved_reference_z_down=read(word,phase,I-density))
            data[f"R{radius:g}_lambda_{twist:.8f}"]=witness
    np.testing.assert_allclose([data["R2_lambda_0.00000000"][o]["plus"] for o in ("XY","YX")],[.5,.125],atol=1e-14)
    np.testing.assert_allclose([data["R2_lambda_0.33333333"][o]["plus"] for o in ("XY","YX")],[.75,.75],atol=1e-14)
    return data


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=2e-12,atol=3e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out=HERE/"independent_results.json"
    nums=compute()
    if p.parse_args().check:
        compare(nums,json.loads(out.read_text(encoding="utf8")))
        print("2980 great-circle and coherent-branch transport verified")
    else:
        out.write_text(json.dumps(nums,indent=2)+"\n",encoding="utf8")
