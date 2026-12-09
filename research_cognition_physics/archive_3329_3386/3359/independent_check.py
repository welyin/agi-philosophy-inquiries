"""Finite elastic energy transmission and an exactly constructible closed-ring defect mode."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SPRINGS=128
WALL_RING=512
PULSE_TIME=600.


def wave_transfer(k,springs,q):
    energy=4*k*np.sin(q/2)**2
    zp=k*(1-np.exp(-1j*q)); zm=zp.conjugate()
    a,b,c,d=np.ones_like(q),np.zeros_like(q),np.zeros_like(q),np.ones_like(q)
    for spring in springs:
        c,d=c-energy*a,d-energy*b
        a,b=a+c/spring,b+d/spring
    m21=(c+d*zp-zp*(a+b*zp))/(zm-zp)
    m22=(c+d*zm-zp*(a+b*zm))/(zm-zp)
    power_t=abs(1/m22)**2
    power_r=abs(m21/m22)**2
    assert np.max(abs(power_t+power_r-1))<2e-8
    return power_t,power_r


def exp_int(w,t):
    return t*np.exp(.5j*w*t)*np.sinc(w*t/(2*math.pi))


def pulse_spectrum(w,w0):
    def window(v):
        side=2*math.pi/PULSE_TIME
        return exp_int(v,PULSE_TIME)/2-(exp_int(v+side,PULSE_TIME)+exp_int(v-side,PULSE_TIME))/4
    return (window(w-w0)-window(w+w0))/(2j)


def open_sample(k,delta,order,n):
    q=(np.arange(n)+.5)*math.pi/n
    omega=2*math.sqrt(k)*np.sin(q/2)
    weight=omega*k*np.sin(q)*np.sqrt(k)*np.cos(q/2)*abs(pulse_spectrum(omega,math.sqrt(2*k)))**2
    weights=weight/weight.sum()
    springs=k+delta*order
    trans,refl=wave_transfer(k,springs,q)
    reverse,_=wave_transfer(k,springs[::-1],q)
    assert abs(weights@(trans-reverse))<1e-11
    return {'carrier_power_transmission':float(wave_transfer(k,springs,np.array([math.pi/2]))[0][0]),
            'pulse_energy_transmitted':float(weights@trans),'pulse_energy_reflected':float(weights@refl)}


def walls(k,delta):
    n=WALL_RING; m=n//2; x=np.arange(n)
    types=np.where((x%2)==(x>=m),1,-1)
    springs=k+delta*types
    # Odd under reflection about site 0. Equal type pairs flank both zeros at 0 and m.
    u=np.zeros(n); u[1]=1
    for j in range(2,n,2):
        u[j+1]=-springs[j-1]*u[j-1]/springs[j]
    u/=np.linalg.norm(u)
    lap=springs*(u-np.roll(u,-1))+np.roll(springs,1)*(u-np.roll(u,1))
    assert np.max(abs(lap-2*k*u))<2e-13
    # Reflection-odd normal coordinates on sites 1..m-1; a local antisymmetric
    # pair of equal/opposite forces maps to a unit vector at an end of this chain.
    off=-springs[1:m-1]
    half=np.diag(np.full(m-1,2*k))+np.diag(off,1)+np.diag(off,-1)
    eig,v=np.linalg.eigh(half)
    idx=int(np.argmin(abs(eig-2*k)))
    w=np.sqrt(eig); target=math.sqrt(2*k)
    T=256*2*math.pi/target
    gain=abs(exp_int(w-target,T)+exp_int(w+target,T))**2/T**2
    data={}
    for label,j,endpoint in [('AA',0,0),('BB',m,m-2)]:
        strength=float((u[(j+1)%n]-u[j-1])**2/2)
        assert abs(strength-v[endpoint,idx]**2)<1e-10
        data[label]={'midgap_residue':strength,'finite_drive_normalized_energy':float((v[endpoint]**2)@gain)}
    return {'frequency':target,'cycles':256,'drive_time':T,
            'nearest_other_odd_frequency_distance':float(np.min(np.delete(abs(w-target),idx))),
            'decay_length_sites_for_amplitude':2/abs(math.log((k+delta)/(k-delta))),'walls':data}


def run():
    base=np.tile([1,-1],SPRINGS//2)
    rng=np.random.default_rng(3359)
    choices={'alternating':base,'two_layers':np.r_[np.ones(SPRINGS//2),-np.ones(SPRINGS//2)],
             'permuted':rng.permutation(base)}
    rows=[]
    for h in (math.pi/2,math.pi/4):
        c=math.cos(h/4);k=2+c
        channels={}
        for label,delta in [('P',(c-1)/2),('Q',1-c)]:
            slab={}
            for name,order in choices.items():
                fine=open_sample(k,delta,order,4096)
                coarse=open_sample(k,delta,order,2048)
                assert abs(fine['pulse_energy_transmitted']-coarse['pulse_energy_transmitted'])<2e-7
                slab[name]=fine
            channels[label]={'springs_A_B':[k+delta,k-delta],'open_slabs':slab,'closed_defects':walls(k,delta)}
        rows.append({'h':h,'lead_k':k,'channels':channels})
    return {'I':1,'t':8,'spacing':1,'open_sample_springs':SPRINGS,'closed_ring_springs':WALL_RING,
            'incoming_duration':PULSE_TIME,'permutation_seed':3359,
            'permuted_order_A_or_B':''.join('A' if v==1 else 'B' for v in choices['permuted']),'results':rows}


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    if isinstance(a,str):return a==b
    return math.isclose(a,b,abs_tol=2e-9,rel_tol=1e-9)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3359 lossless finite pulses and opposite domain-wall modes passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
