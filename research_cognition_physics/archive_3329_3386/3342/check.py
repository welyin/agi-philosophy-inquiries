"""Direct SU(2) Haar projections, finite-pulse bounds and blind signed work/impulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE=Path(__file__).resolve().parent


def rotation(angle,axis):
    n=np.asarray(axis)
    skew=np.array([[0.,-n[2],n[1]],[n[2],0.,-n[0]],[-n[1],n[0],0.]])
    angle=np.asarray(angle)[...,None,None]
    return np.cos(angle)*np.eye(3)+(1-np.cos(angle))*np.outer(n,n)+np.sin(angle)*skew


def kernel(rot,m,x):
    h=np.linalg.matrix_power(rot,m)@(rot-np.eye(3))
    if x is None:
        return h
    singular=np.sqrt(np.maximum(0.,3-rot.trace(axis1=-2,axis2=-1)))
    return h*(x*np.sinc(x*singular/np.pi))[...,None,None]


def haar(cfg,m,x):
    n=cfg["haar_polar_order"]
    theta=np.pi*np.arange(1,n+1)/(n+1)
    weights=2*np.sin(theta)**2/(n+1)
    zs,ws=leggauss(cfg["relative_axis_order"])
    u=rotation(2*theta,[0,0,1])
    f=kernel(u,m,x)
    norm=np.dot(weights,np.sum(f*f,axis=(1,2)))/3
    corr=np.zeros(n)
    # Conjugation invariance fixes the axis of U; the axis of H is integrated independently.
    for z,w in zip(zs,ws):
        h_inverse=rotation(-2*theta,[math.sqrt(1-z*z),0,z])
        combined=h_inverse[:,None,:,:]@u[None,:,:,:]
        g=kernel(combined,m,x)
        inner=np.sum(g*f[None,:,:,:],axis=(-2,-1))/3
        corr+=w/2*(inner@weights)
    p=[]
    for j in range(5):
        character=np.sin((2*j+1)*theta)/np.sin(theta)
        p.append((2*j+1)*np.dot(weights,character*corr)/norm)
    return norm,p


def leakage(cfg,m,jweights,x,duration,background):
    I=cfg["inertia"]
    js=np.arange(len(jweights))
    arg=js*(js+1)*duration/(2*I)
    line=x*np.sqrt(2*np.array(jweights))*np.sinc(arg/np.pi)
    norm=np.linalg.norm(line)
    z=2*x
    # In the B channel the number of partner hops is odd. Sum every other Dyson word.
    tail=math.sinh(z)-z+math.expm1(background*duration)*math.sinh(z)
    lower=max(0.,line[2]-tail)**2/(norm+tail)**2
    upper=min(1.,(line[2]+tail)**2/(norm-tail)**2)
    return {"p_B_interval":[(norm-tail)**2,(norm+tail)**2],
            "p_J2_given_B_interval":[lower,upper],"discarded_amplitude_bound":tail}


def h2(b,m):
    h=.5*np.exp(1j*m*b)*np.expm1(1j*b)
    return np.array([[0,h.conjugate()],[h,0]])


def advance(h,dt):
    vals,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*dt*vals))@v.conj().T


def oscillator(s,w,w0):
    c,z=math.cos(s),math.sin(s)
    return np.array([[c,w0/w*z],[-w/w0*z,c]])


def hold_impulse(cfg,m,steps):
    b0,b1=cfg["hold_initial_angle"],cfg["hold_final_angle"]
    scale=math.sqrt(cfg["hopping"]/(2*cfg["inertia"]))
    w0,w1=math.sin(b0/2),math.sin(b1/2)
    _,v=np.linalg.eigh(h2(b0,m))
    state=v[:,0]
    cov=np.eye(2)/2
    if steps:
        dt=scale*cfg["hold_rise_duration"]/steps
        for k in range(steps):
            b=b0+(b1-b0)*(k+.5)/steps
            state=advance(h2(b,m),dt)@state
            w=math.sin(b/2)
            s=oscillator(w*dt,w,w0)
            cov=s@cov@s.T
    hp=.5j*np.exp(1j*m*b1)*((m+1)*np.exp(1j*b1)-m)
    derivative=np.array([[0,hp.conjugate()],[hp,0]])
    wprime=.5*math.cos(b1/2)
    angle=cfg["hold_omega_time"]
    points,weights=leggauss(40)
    terms=np.zeros(2)
    for s,wt in zip(angle*(1+points)/2,weights*angle/2):
        psi=advance(h2(b1,m),s/w1)@state
        trans=oscillator(s,w1,w0)
        qq=(trans@cov@trans.T)[0,0]
        terms+=wt*np.array([-2*np.vdot(psi,derivative@psi).real/w1,-4*wprime*qq/w0])
    return terms


def calculate(cfg):
    gamma=math.sqrt(cfg["hopping"]/(8*cfg["inertia"]))
    x=cfg["parked_gamma_tau"]
    rows=[]
    for m in cfg["connections"]:
        q=[.5,.5,0.] if m==0 else [1/18,2/3,5/18]
        total,p=haar(cfg,m,None)
        assert abs(total-2)<1e-12 and np.allclose(p[:3],q,atol=1e-12)
        assert max(abs(k) for k in p[3:])<1e-13
        finite_norm,finite_p=haar(cfg,m,x)
        parked=leakage(cfg,m,q,x,x/gamma,0.)
        unpark=cfg["unparked_duration"]
        active=leakage(cfg,m,q,unpark*gamma,unpark,12*cfg["hopping"])
        assert parked["p_J2_given_B_interval"][0]<=finite_p[2]<=parked["p_J2_given_B_interval"][1]
        ideal=hold_impulse(cfg,m,0)
        direct=hold_impulse(cfg,m,160)
        coarse=hold_impulse(cfg,m,80)
        assert max(abs(direct-coarse))<7e-8
        b0,b1=cfg["hold_initial_angle"],cfg["hold_final_angle"]
        k=.5/math.tan(b1/2)
        r=math.sin(b1/2)/math.sin(b0/2)
        d=(m+.5)*(b1-b0)
        T=cfg["hold_omega_time"]
        analytic=k*(2*math.cos(d)-r-1/r)*T-((m+.5)*math.sin(d)+k*(r-1/r)/2)*math.sin(2*T)
        assert abs(ideal.sum()-analytic)<2e-13
        rows.append({"m":m,"linear_B_norm_squared_per_x2":total,
                     "single_hop_j012":q,"conditional_I_times_rotor_energy":2*q[1]+6*q[2],
                     "ramsey_at_pi_I_over_4":[q[0],q[2]-q[1]],
                     "parked_finite_pulse_bounds":parked,
                     "unparked_finite_pulse_bounds":active,
                     "fixed_U_pulse_p_B":finite_norm,"fixed_U_pulse_j0_to_j4_given_B":finite_p,
                     "sudden_hold_impulse":analytic,"finite_rise_plateau_impulses":direct.tolist(),
                     "finite_rise_net_plateau_impulse":direct.sum()})
    return {"rows":rows,"original_fundamental_I_times_energy":.75,
            "parked_pulse_time":x/gamma,"ramsey_delay":math.pi*cfg["inertia"]/4}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-15)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    results=calculate(cfg)
    path=HERE/"results.json"
    if p.parse_args().check:
        assert equal(results,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3342 physical rotor selection, finite-pulse bounds and independent signed hold impulse verified")
