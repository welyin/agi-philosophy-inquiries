"""Transport two degenerate dark states of the original reciprocal four-mode resonator."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
J=np.array([[0.,-1.],[1.,0.]])
P=[]
for offset in [0,2]:
    block=np.zeros((6,6),complex)
    block[2+offset:4+offset,2+offset:4+offset]=1j*J
    P.append(block)


def rotation(theta):
    return np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])


def instrument(weights,C,R):
    rows=[]
    derivatives=[]
    for atom in range(2):
        x=C+(atom-.5)*R
        rows.append((np.sqrt(weights)[:,None]*np.stack((np.cos(x),np.sin(x)),axis=1)).ravel())
        derivatives.append(np.sqrt(weights)[:,None]*np.stack((-np.sin(x),np.cos(x)),axis=1))
    h=np.zeros((6,6))
    h[:2,2:]=rows
    h[2:,:2]=h[:2,2:].T
    dh=np.zeros((4,6,6))
    for i in range(2):
        for a in range(2):
            cols=slice(2+2*i,4+2*i)
            dh[i,a,cols]=derivatives[a][i]
            dh[i+2,a,cols]=(a-.5)*derivatives[a][i]
    dh+=dh.swapaxes(1,2).copy()
    return h,dh


def dark(weights,C,R):
    c=np.sqrt(weights)*np.cos(R/2)
    s=np.sqrt(weights)*np.sin(R/2)
    e=J@c/np.linalg.norm(c)
    o=J@s/np.linalg.norm(s)
    V=np.zeros((6,2))
    for axis in [0,1]:
        V[2+2*axis:4+2*axis]=rotation(C[axis])@np.diag([e[axis],o[axis]])
    return V,e*o


def dmean(observer,columns):
    return (columns.conj().T@observer@columns)


def ramp(x):
    return x**3*(10+x*(-15+6*x)),30*x*x*(1-x)**2


def evolve(weights,path,duration,steps,angle):
    start,_=dark(weights,path[0][:2],path[0][2:])
    columns=start.astype(complex)
    chirality=np.array([1.,1j])/np.sqrt(2)
    impulse=np.zeros(2)
    work=0.
    for first,last in zip(path,path[1:]):
        v=last-first
        for m in range(steps):
            fraction,slope=ramp((m+.5)/steps)
            pos=first+fraction*v
            H,dH=instrument(weights,pos[:2],pos[2:])
            eig,basis=np.linalg.eigh(H)
            half=(basis*np.exp(-.5j*eig*duration/steps))@basis.T
            mid=half@columns
            state=mid@chirality
            deriv=(np.einsum("i,bij,j->b",state.conj(),dH,state)).real
            impulse-=deriv[:2]*duration/steps
            work+=np.dot(deriv,v)*slope/steps
            columns=half@mid
    end,_=dark(weights,path[-1][:2],path[-1][2:])
    target=end@rotation(angle)
    projected=end.T@columns
    singular=np.linalg.svd(projected,compute_uv=False)
    pin=np.array([np.vdot(start@chirality,obs@(start@chirality)).real for obs in P])
    pout=np.array([np.vdot(columns@chirality,obs@(columns@chirality)).real for obs in P])
    hend,_=instrument(weights,path[-1][:2],path[-1][2:])
    eout=np.vdot(columns@chirality,hend@(columns@chirality)).real
    assert np.linalg.norm(columns.conj().T@columns-np.eye(2))<1e-10
    assert np.max(np.abs(impulse+pout-pin))<.0002
    assert abs(eout-work)<.0003
    return {"time_per_leg":duration,"steps_per_leg":steps,
            "even_to_odd_probability":abs(projected[1,0])**2,
            "worst_isometry_error_including_leakage":np.linalg.norm(columns-target,ord=2),
            "maximum_leakage_probability":max(0.,1-singular[-1]**2),
            "entangled_reference_target_fidelity":abs(np.trace(target.conj().T@columns)/2)**2,
            "two_endpoint_mechanical_impulse_plus_chiral":impulse.tolist(),
            "minus_change_in_photon_momentum":(pin-pout).tolist(),
            "drive_work_on_plus_chiral":work,"final_internal_energy_plus_chiral":eout}


def calculate(par):
    w=np.array(par["axis_weights"])
    r0=np.array(par["relative_start"])
    r1=np.array(par["relative_end"])
    shift=par["center_shift"]
    q0=np.r_[[0.,0.],r0]
    q1=np.r_[[shift,0.],r0]
    q2=np.r_[[shift,0.],r1]
    q3=np.r_[[0.,0.],r1]
    _,l0=dark(w,q0[:2],r0)
    _,l1=dark(w,q0[:2],r1)
    angle=shift*(l1[0]-l0[0])
    runs={}
    for key,path,theta in [("separation_only",[q0,q3],0.),("closed_rectangle",[q0,q1,q2,q3,q0],angle)]:
        runs[key]=[evolve(w,path,t,math.ceil(t/par["step"]),theta) for t in par["leg_times"]]
        runs[key].append(evolve(w,path,par["leg_times"][-1],2*math.ceil(par["leg_times"][-1]/par["step"]),theta))
    return {"dark_projected_momentum_at_start":l0.tolist(),"dark_projected_momentum_at_end":l1.tolist(),
            "predicted_mechanical_open_impulse_plus":(l0-l1).tolist(),
            "adiabatic_loop_angle":angle,"adiabatic_even_to_odd":math.sin(angle)**2,
            "finite_time_runs":runs}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    target=HERE/"results.json"
    if args.check:
        assert same(result,json.loads(target.read_text(encoding="utf8")))
        print("3409 reciprocal dark transport, field recoil and finite-time work verified.")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
