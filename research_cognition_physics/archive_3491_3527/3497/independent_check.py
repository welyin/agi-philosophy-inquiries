"""Uniform y Peierls pulse on all 100 real orbitals, with a momentum-resolved dark-return detector."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
SPIN=[X,Y,Z]
SIGNS=np.array(list(itertools.product((-1,1),repeat=3)))
ID=np.eye(2)


def build(k, amplitude, mass, gap, separate, derivative=False):
    p=np.array([k,amplitude,0.])
    h=np.zeros((100,100),complex)
    active=Y*np.cos(amplitude) if derivative else sum(v*s for v,s in zip(np.sin(p),SPIN))
    h[:4,:4]=np.kron(X,active)
    if not derivative:
        h[:4,:4]+=mass*np.kron(Z,ID)
    for tau in range(2):
        start=4+48*tau
        if not derivative:
            h[start:start+48,start:start+48]=(-1 if tau==0 else 1)*gap*np.eye(48)
        for arm,signs in enumerate(SIGNS):
            for axis in range(3):
                if derivative and axis!=1:
                    continue
                r=axis if separate else 0
                a=start+2*(3*arm+r)
                phase=np.exp(1j*signs[axis]*p[axis])
                c=1j*phase if derivative else signs[axis]*(phase-1)
                h[a:a+2,2*tau:2*tau+2]+=math.sqrt(gap/16)*c*SPIN[axis]
        h[2*tau:2*tau+2,start:start+48]=h[start:start+48,2*tau:2*tau+2].conj().T
    return h


def dark(k,start):
    orbit=np.eye(24,dtype=complex)
    if k!=0:
        c=np.zeros(24,dtype=complex)
        c[::3]=SIGNS[:,0]*(np.exp(1j*SIGNS[:,0]*k)-1)
        orbit-=np.outer(c,c.conj())/np.vdot(c,c).real
    out=np.zeros((100,100),complex)
    out[start:start+48,start:start+48]=np.kron(orbit,ID)
    return out


def sample(k,mass,gap):
    hc=build(k,0,mass,gap,False)
    assert np.max(abs(hc-build(k,0,mass,gap,True)))==0
    e,v=np.linalg.eigh(hc)
    sea=v[:,e<0]
    empty=v[:,e>0]
    assert sea.shape[1]==50
    detector=dark(k,52)
    low_dark=dark(k,4)
    assert np.linalg.norm(hc@detector-gap*detector)<1e-12
    assert np.linalg.norm(detector@sea)<2e-13
    bright_gap=np.min(abs(e[abs(e-gap)>1e-9]-gap))
    time=math.pi/(gap+mass)
    results=[]
    for separate in (True,False):
        current=build(k,0,mass,gap,separate,True)
        path=detector@current@sea
        weights=np.sum(abs(path)**2,axis=0)
        analytic_ratio=1 if separate or k==0 else math.sin(k/2)**2
        factor=gap/2*analytic_ratio
        actual=np.sum(abs(sea[2:4])**2,axis=0)
        assert np.max(abs(weights-factor*actual))<2e-12
        omega=gap-e[e<0]
        response=np.sum(weights*(2*np.sin(time*omega/2)/omega)**2)
        pulses=[]
        for amp in (.04,.12):
            on=build(k,amp,mass,gap,separate)
            energies,basis=np.linalg.eigh(on)
            u=(basis*np.exp(-1j*time*energies))@basis.conj().T
            excited=u@sea
            final_empty=u@empty
            high_count=np.linalg.norm(detector@excited)**2
            hole_count=np.linalg.norm(low_dark@final_empty)**2
            transition=np.abs(v.conj().T@excited)**2
            holes=np.abs(sea.conj().T@final_empty)**2
            work=np.sum(e[e>0,None]*transition[e>0])+np.sum((-e[e<0,None])*holes)
            def energy(h,state):
                return np.vdot(state,h@state).real
            work_on=energy(on-hc,sea)
            work_off=energy(hc-on,excited)
            assert abs(work-work_on-work_off)<1e-11
            pulses.append(dict(phase=amp, dark_high_particles=high_count, dark_low_holes=hole_count,
                               all_created_particles=np.sum(transition[e>0]), work=work,
                               switch_on_work=work_on, switch_off_work=work_off))
        results.append(dict(wiring="tag" if separate else "coherent", current_weight=weights.sum(),
                            weak_pulse_dark_count_over_amp2=response,pulses=pulses))
    ratio=1 if k==0 else math.sin(k/2)**2
    assert abs(results[1]["current_weight"]/results[0]["current_weight"]-ratio)<2e-13
    finite=[y["dark_high_particles"]/x["dark_high_particles"]
            for x,y in zip(results[0]["pulses"],results[1]["pulses"])]
    return dict(k=k, mass=mass,gap=gap, time=time, static_dark_rank_per_sign=int(round(np.trace(detector).real)),
                nearest_line_separation=bright_gap, weak_ratio=ratio,finite_pulse_ratios=finite, measurements=results)


def run():
    m,gap=.25,12.
    current=build(0.,0.,m,gap,True,True)
    # k=0: all auxiliary levels are dark at zero source. Remove (or empty) the active ports.
    frozen_low=np.eye(100,dtype=complex)[:,4:52]
    pop_empty_active=np.linalg.norm(current[:4]@frozen_low)**2
    removed_active=np.linalg.norm(current[4:,4:])**2
    assert removed_active==0 and abs(pop_empty_active-gap)<1e-12
    return dict(removed_active_current_weight=removed_active,
                unfilled_active_low_aux_occupied_weight=pop_empty_active,
                rows=[sample(k,m,d) for m,d in ((.25,12.),(.8,12.),(.8,48.))
                      for k in (0,math.pi/3,math.pi/2,2*math.pi/3)])


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str): return x==y
    return math.isclose(x,y,abs_tol=2e-10,rel_tol=2e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    data=run()
    path=HERE/"independent_results.json"
    if check:
        assert close(data,json.loads(path.read_bytes()))
        print("3497 independent OK: 100-orbital source, static dark rails, finite pulse, holes and work")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
