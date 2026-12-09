"""Clamp reaction from two half-filled roots and four boson quadratures under a finite ramp."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
B0, B1, RAMP, INERTIA = .4, .6, .4, 1.e12
GAMMA = math.sqrt(1/(8*INERTIA))


def omega(b):
    return 2*math.sin(b/2)


def field(b, m):
    s=np.array([1.,-1.])
    z=np.exp(1j*s*b)
    u=z**m*(z-1)
    du=1j*s*z**m*((m+1)*z-m)
    return u,du


def spin_step(psi,u,w,dt):
    off=np.column_stack((u*psi[:,1],u.conj()*psi[:,0]))
    return math.cos(w*dt)*psi - 1j*math.sin(w*dt)/w*off


def osc_step(cov,w,dt):
    c,s=math.cos(w*dt),math.sin(w*dt)
    mat=np.array([[c,s/w],[-w*s,c]])
    return mat@cov@mat.T


def expectations(psi,cov,b,m):
    w=omega(b); u,du=field(b,m)
    overlap=psi[:,0].conj()*psi[:,1]
    energies=2*(u*overlap).real
    fferm=float(-2*np.sum((du*overlap).real))
    fosc=-4*w*math.cos(b/2)*cov[0,0]
    eosc=2*(cov[1,1]+w*w*cov[0,0])
    return np.array([fferm,fosc]),np.array([np.sum(energies),eosc]),(1+energies/w)/2


def schedule(stage,s,dur):
    if stage=='hold': return B1,0.
    left,right=(B0,B1) if stage=='out' else (B1,B0)
    return (left+(right-left)*(1-math.cos(math.pi*s))/2,
            (right-left)*math.pi*math.sin(math.pi*s)/(2*dur))


def run_pulse(m,steps,ramp=RAMP):
    u,_=field(B0,m); w0=omega(B0)
    psi=np.column_stack((-u/w0,np.ones(2)))/math.sqrt(2)
    cov=np.diag([1/(2*w0),w0/2])
    force0,energy0,_=expectations(psi,cov,B0,m)
    assert abs(sum(force0))<1e-13 and abs(sum(energy0))<1e-13
    stages=[]
    impulse=np.zeros(2); work=np.zeros(2)
    for stage,duration in [('out',ramp),('hold',math.pi/(2*omega(B1))),('back',ramp)]:
        dt=duration/steps
        imp=np.zeros(2); wext=np.zeros(2)
        for k in range(steps):
            b,bdot=schedule(stage,(k+.5)/steps,duration)
            u,_=field(b,m); w=omega(b)
            mid=spin_step(psi,u,w,dt/2); mid_cov=osc_step(cov,w,dt/2)
            F,_,_=expectations(mid,mid_cov,b,m)
            imp+=dt*F
            wext-=dt*F*bdot
            psi=spin_step(mid,u,w,dt/2); cov=osc_step(mid_cov,w,dt/2)
        impulse+=imp; work+=wext
        stages.append({'stage':stage,'impulse_on_coordinate_fermion_boson':imp.tolist(),
                       'total_impulse_on_coordinate':float(sum(imp)),
                       'work_on_internal_over_gamma_fermion_boson':wext.tolist()})
    _,energies,upper=expectations(psi,cov,B0,m)
    assert np.max(abs(np.linalg.norm(psi,axis=1)-1))<1e-11
    assert abs(np.linalg.det(cov)-.25)<1e-10
    return {'stages':stages,'fermion_upper_probability_each_root':upper.tolist(),
            'quanta_per_real_boson':energies[1]/(4*w0)-.5,
            'net_internal_impulse_on_coordinate':float(sum(impulse)),
            'net_clamp_impulse_on_coordinate':float(-sum(impulse)),
            'final_energy_increase_over_gamma_fermion_boson':(energies-energy0).tolist(),
            'net_work_on_internal_over_gamma':float(sum(work)),
            'energy_minus_work_over_gamma':float(sum(energies-energy0-work))}


def calculate():
    w0,w1=omega(B0),omega(B1); hold=math.pi/(2*w1)
    cases=[]
    for m in (0,1):
        delta=(m+.5)*(B1-B0)
        exact=math.cos(B1/2)*hold*(2*math.cos(delta)-w1/w0-w0/w1)
        # Finite-period measurement is independently integrated directly from
        # the exact constant-H evolution of the initial state at the outer end.
        u0,_=field(B0,m); u1,_=field(B1,m)
        psi=np.column_stack((-u0/w0,np.ones(2)))/math.sqrt(2)
        cov=np.diag([1/(2*w0),w0/2]); sampled=[]
        for t in (np.arange(96)+.5)*hold/96:
            F,_,_=expectations(spin_step(psi,u1,w1,t),osc_step(cov,w1,t),B1,m)
            sampled.append(sum(F))
        assert abs(hold*np.mean(sampled)-exact)<1e-12
        low,mid,high=[run_pulse(m,n) for n in (128,256,512)]
        change=abs(high['net_internal_impulse_on_coordinate']-mid['net_internal_impulse_on_coordinate'])
        prev=abs(mid['net_internal_impulse_on_coordinate']-low['net_internal_impulse_on_coordinate'])
        cases.append({'m':m,'sudden_hold_impulse':exact,
                      'sudden_upper_probability_per_root':math.sin(delta)**2,
                      'finite_ramp_512_steps_each_stage':high,
                      'impulse_change_256_to_512':change,'refinement_ratio':prev/change})
        assert abs(high['energy_minus_work_over_gamma'])<1e-6 and change<2e-5
    sign_test={}
    for m in (0,1):
        val=[run_pulse(m,n,.3822)['net_internal_impulse_on_coordinate'] for n in (256,512,1024)]
        assert (val[-1]<0)==(m==0) and abs(val[-1]-val[-2])<1e-6
        sign_test[str(m)]=val
    return {'inputs':{'b0':B0,'b1':B1,'I':INERTIA,'gamma':GAMMA,'ramp_duration_in_gamma_t':RAMP,
                      'hold_duration_in_gamma_t':hold,'real_boson_modes':4,'cartan_occupancy':0},
            'physical_ramp_duration':RAMP/GAMMA,'physical_hold_duration':hold/GAMMA,
            'peak_relative_rotor_kinetic_energy':(INERTIA/4)*(GAMMA*(B1-B0)*math.pi/(2*RAMP))**2,
            'partner_cases':cases,'additional_net_impulse_at_ramp_03822_256_512_1024_steps':sign_test}


def encode(value):
    if isinstance(value,dict): return {k:encode(v) for k,v in value.items()}
    if isinstance(value,list): return [encode(v) for v in value]
    if isinstance(value,(float,np.floating)): return float(f'{value:.10g}')
    return value


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list): return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    if isinstance(a,str): return a==b
    return math.isclose(a,b,abs_tol=2e-8,rel_tol=1e-7)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--check',action='store_true'); args=parser.parse_args()
    results=encode(calculate()); target=HERE/'independent_results.json'
    if args.check:
        if not close(results,json.loads(target.read_text(encoding='utf-8'))): raise SystemExit('3339 mismatch')
        print('3339 finite-time clamp impulse and work verified')
    else:
        target.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
