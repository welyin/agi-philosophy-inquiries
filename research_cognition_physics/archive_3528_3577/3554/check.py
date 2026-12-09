"""Common-position translations controlled by two spin ones; compare raw space and Bloch ports."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IDENT = np.eye(3)
RAISE = math.sqrt(2)*np.diag([1.,1.],1)
SPIN = ((RAISE+RAISE.T)/2,(RAISE-RAISE.T)/(2j),np.diag([1.,0.,-1.]))
TOTAL = [np.kron(s,IDENT)+np.kron(IDENT,s) for s in SPIN]
C2 = sum(s@s for s in TOTAL)
P2 = C2@(C2-2*np.eye(9))/24
SOURCE = np.array([0,0,1,0,2,0,1,0,0])/math.sqrt(6)


def rot(s,k):
    return IDENT-1j*np.sin(k)*s+(np.cos(k)-1)*(s@s)


def quaternion(k):
    cx,cy,cz=np.cos(k/2)
    sx,sy,sz=np.sin(k/2)
    w=cx*cy*cz+sx*sy*sz
    vector=np.array([sx*cy*cz-cx*sy*sz, cx*sy*cz+sx*cy*sz, cx*cy*sz-sx*sy*cz])
    return 2*math.atan2(np.linalg.norm(vector),w),vector/np.linalg.norm(vector)


def bloch(k):
    step=np.eye(3,dtype=complex)
    for s,angle in zip(SPIN,k):
        step=rot(s,angle)@step
    return step,np.kron(step,step)


def sectors(axis):
    component=sum(x*s for x,s in zip(axis,TOTAL))
    values,vec=np.linalg.eigh(component)
    return [vec[:,abs(values-m)<1e-9]@vec[:,abs(values-m)<1e-9].conj().T for m in range(-2,3)]


def verify_herald(U,step,poly,weights):
    # Every input column travels with a physical auxiliary spin and its Bell reference.
    bell=np.eye(3).reshape(-1)/math.sqrt(3)
    amplitudes=np.sqrt(np.asarray(weights)/sum(weights))
    aux=np.kron(step,IDENT)
    output=np.zeros((9,9),complex)
    tagged=np.zeros((9,9),complex)
    for amp,sign,power,move in zip(amplitudes,(1,-1,1,-1),(3,2,1,0),(False,True,True,False)):
        branch=amp*np.multiply.outer(aux@bell if move else bell,np.linalg.matrix_power(U,power))
        post=sign*amp*np.einsum("a,aij->ij",bell.conj(),branch)
        output+=post
        tagged+=post.conj().T@post
    assert np.max(abs(output-poly))<4e-14
    assert np.max(abs(tagged-(1+abs(np.trace(step))**2)*np.eye(9)/32))<4e-14
    return float(tagged[0,0].real)


def mode(index,params):
    k=np.asarray(index)*2*math.pi/params["box_cells"]
    omega,axis=quaternion(k)
    step,U=bloch(k)
    projectors=sectors(axis)
    spectral=sum(np.exp(-1j*m*omega)*p for m,p in zip(range(-2,3),projectors))
    assert np.max(abs(spectral-U))<1e-13
    chi=np.trace(step)
    poly=(U@U@U-chi*U@U+chi*U-np.eye(9))/8
    tagged=verify_herald(U,step,poly,params["filter_path_weights"])
    success=(math.sin(omega)*math.sin(omega/2)*math.sin(3*omega/2))**2
    extremes=projectors[0]+projectors[-1]
    assert np.max(abs(poly.conj().T@poly-success*extremes))<1e-13
    weights=np.array([np.vdot(SOURCE,p@SOURCE).real for p in projectors])
    out=np.linalg.matrix_power(U,params["read_periods"])@SOURCE
    grad=[]
    for direction in np.eye(3):
        delta=1e-5*direction
        grad.append((quaternion(k+delta)[0]-quaternion(k-delta)[0])/(2e-5))
    return dict(index=index,angle=omega,effective_axis=list(axis),frequencies=[m*omega for m in range(-2,3)],
                group_velocity_m1=grad,initial_branch_weights=list(weights),
                psi20_return=abs(np.vdot(SOURCE,out))**2,
                raw_joint_P00=abs(out[4])**2,raw_first_P0=float(np.sum(abs(out[3:6])**2)),
                filter_probability_extremal=success, tagged_paths_false_success_m0=tagged,
                filter_probability_given_source=float(np.vdot(poly@SOURCE,poly@SOURCE).real))


def real_run(psi,n):
    # At most 2n in each direction. Pad one empty site on either side.
    side=4*n+3
    center=side//2
    pos=(center,center,center)
    x=np.zeros((side,side,side,9),complex)
    x[pos]=psi
    projectors=[sectors(v) for v in np.eye(3)]
    for _ in range(n):
        for axis,proj in enumerate(projectors):
            y=np.zeros_like(x)
            for shift,p in zip(range(-2,3),proj):
                y+=np.roll(x@p.T,shift,axis=axis)
            x=y
    assert abs(np.linalg.norm(x)-1)<2e-13
    return x


def spatial_summary(x):
    prob=abs(x)**2
    center=x.shape[0]//2
    origin=(center,)*3
    position=np.indices(x.shape[:3])-center
    radius2=np.sum(position**2,axis=0)
    return dict(origin=float(sum(prob[origin])),joint_origin_00=float(prob[origin+(4,)]),
                all_positions_joint_00=float(np.sum(prob[...,4])),
                far_r2_ge_20=float(np.sum(prob[radius2>=20])),
                mean_r2=float(np.sum(radius2*np.sum(prob,axis=-1))))


def calculate(params):
    assert np.linalg.norm(P2@SOURCE-SOURCE)<1e-14
    rows=[mode(index,params) for index in params["momenta"]]
    n=params["local_periods"]
    true=real_run(SOURCE,n)
    occupied=[2,4,6]
    mixture=[spatial_summary(real_run(np.eye(9)[i],n)) for i in occupied]
    classical={name:float(sum(abs(SOURCE[i])**2*r[name] for i,r in zip(occupied,mixture)))
               for name in mixture[0]}
    # Raw position amplitudes Fourier transformed independently against the 9-state step.
    position=np.indices(true.shape[:3])-true.shape[0]//2
    k=2*np.pi*np.array(params["momenta"][-1])/params["box_cells"]
    wave=np.exp(-1j*np.tensordot(k,position,axes=1))
    error=float(np.max(abs(np.einsum("xyz,xyza->a",wave,true)-
                           np.linalg.matrix_power(bloch(k)[1],n)@SOURCE)))
    assert error<1e-13
    dephased_j2=float(sum(abs(SOURCE[i])**2*P2[i,i].real for i in occupied))
    return dict(modes=rows,local=dict(true=spatial_summary(true),same_marginals_dephased=classical,
                                      true_j2=1.,dephased_j2=dephased_j2,raw_Fourier_error=error))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=5e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3554 original two spin ones, real-space walk and finite heralded filter verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
