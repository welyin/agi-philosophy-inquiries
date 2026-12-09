"""Finite density pulses on two 27-channel rings with an SU(3) restriction ambiguity."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
F=np.eye(4)
SIX=np.array([F[i]+F[j] for i,j in itertools.combinations(range(4),2)])
MATERIALS={'A':np.vstack([F,F,-F,-F,SIX,np.zeros((5,4))]),
           'B':np.vstack([F,F,F,-F,-F,-F,np.zeros((3,4))])}
HS=np.array([2,-1,-1,0])
G=np.array([1,1,1,-3])
SHIFT=np.roll(np.eye(4),1,axis=0)
SITE=np.arange(4)
H=math.pi/4
TIME=80.
PULSE_AREA=.01
ETA=PULSE_AREA/TIME


def hopping(phi,t=1.):
    edge=-t*np.exp(-1j*phi/4)*SHIFT
    return edge+edge.conjugate().T


def omega(m):
    return 2*(math.cos(m*H/4)+math.sin(m*H/4))


def read_calibration():
    eig,vec=np.linalg.eigh(hopping(0))
    density=np.cos(SITE*math.pi/2)
    start=np.exp(-.24j*density)*vec[:,0]
    vals=[]
    for tau in (.5,1.):
        state=vec@(np.exp(-1j*tau*eig)*(vec.conj().T@start))
        vals.append(float(np.vdot(state,density*state).real))
    ratio=vals[1]/(2*vals[0])
    eps=2e-5
    candidates=[math.acos((vals[1]+x*eps)/(2*(vals[0]+y*eps)))
                for x,y in itertools.product((-1,1),repeat=2)]
    assert abs(math.acos(ratio)-1)<1e-13
    return {'time_delays':[.5,1.],'onsite_kick':.24,'mean_density_per_particle':vals,
            'recovered_t':math.acos(ratio),'each_mean_error':eps,'t_interval':[min(candidates),max(candidates)]}


def pump(m,steps):
    phi=m*H; base=hopping(phi); eig,frame=np.linalg.eigh(base)
    state=frame[:,0].copy()
    dt=TIME/steps
    # Midpoint piecewise-constant one-body propagators of the physical scalar grating.
    for n in range(steps):
        t=(n+.5)*dt
        drive=-2*ETA*np.cos(math.pi*SITE/2-omega(-2)*t)
        energies,v=np.linalg.eigh(base+np.diag(drive))
        state=v@(np.exp(-1j*energies*dt)*(v.conj().T@state))
    populations=abs(frame.conj().T@state)**2
    assert abs(populations.sum()-1)<1e-10
    return float(np.dot(eig-eig[0],populations)/(omega(-2)*PULSE_AREA**2))


def counts(w,source):
    return {str(m):int(np.count_nonzero(w@source==m)) for m in range(-3,4)}


def run():
    cal=read_calibration()
    uncertainty=max(abs(t-1) for t in cal['t_interval'])
    fine={m:pump(m,2400) for m in range(-3,4)}
    coarse={m:pump(m,1200) for m in range(-3,4)}
    target=omega(-2)
    xmax=1+uncertainty
    # Absolute conservative error of normalized work relative to the resonant count,
    # valid for any 27 allowed integer charges m=-3,...,3 in the pre-crossing branch.
    resonant_error=27*(uncertainty+(target*uncertainty*TIME/2)**2/3)
    leakage=max(omega(m)*xmax/target*(2/(TIME*(abs(omega(m)-target)-omega(m)*uncertainty)))**2
                for m in range(-3,4) if m!=-2)
    counter=max(omega(-m)*xmax/target*(2/(TIME*(target+omega(-m)*(1-uncertainty))))**2
                for m in range(-3,4))
    lam=2*PULSE_AREA
    rem_odd=math.sinh(lam)-lam
    rem_even=math.cosh(lam)-1
    nonlinear=27*4*xmax*(2*lam*rem_odd+rem_odd**2+rem_even**2)/(target*PULSE_AREA**2)
    total=resonant_error+27*(leakage+counter)+nonlinear
    obs_error=.04
    assert total+obs_error<.5
    p=np.array([0,1,-1,0])/math.sqrt(2)
    q=np.array([1,1,1,-3])/math.sqrt(12)
    rows=[]
    for name,w in MATERIALS.items():
        cg=counts(w,G)
        read=sum(cg[str(m)]*fine[m] for m in fine)
        coarse_read=sum(cg[str(m)]*coarse[m] for m in coarse)
        assert abs(read-coarse_read)<.003 and abs(read-cg['-2'])<total
        yp,yq=w@p,w@q
        angles=(w@HS)*H/4
        diff=(yp**2-yq**2)@np.cos(angles)
        rows.append({'material':name,'H_counts':counts(w,HS),'G_counts':cg,
                     'same_zero_field_probe_norm':float(np.dot(yp,yp)),
                     'H_normalized_stiffness_P_minus_Q':float(diff/np.dot(yp,yp)),
                     'G_normalized_absorbed_work':read,'coarser_time_normalized_work':coarse_read,
                     'energy_absorbed':read*target*PULSE_AREA**2})
    assert rows[0]['H_counts']==rows[1]['H_counts']
    return {'calibration':cal,'common_h':H,'T':TIME,'eta':ETA,'drive_frequency':target,'rows':rows,
            'required_normalized_work_precision':obs_error,'worst_resonance_error':resonant_error,
            'worst_off_resonance':27*leakage,'worst_counter_rotating':27*counter,
            'worst_nonlinear_Dyson':nonlinear,'total_integer_recovery_error_including_readout':total+obs_error}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3350 finite-pulse charge count and subgroup ambiguity passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
