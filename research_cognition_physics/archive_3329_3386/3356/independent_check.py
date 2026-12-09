"""Reciprocal finite rotor/support wavepackets and the fourth rail clock."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
N, DIST, IMPULSE=64,13,.05
MASS, SPRING=600000.,4.
INERTIA=MASS/68
PORT=np.array([2,-1,-1,0])
FRAME=np.array([PORT/math.sqrt(6),np.array([0,1,-1,0])/math.sqrt(2),
                np.array([1,1,1,-3])/math.sqrt(12)]).T
SUBSETS=np.array(list(itertools.product((0,1),repeat=4)))
CHARGES=SUBSETS@FRAME
p=(1+1/math.sqrt(3))/2
PROB=p**SUBSETS.sum(1)*(1-p)**(4-SUBSETS.sum(1))
BACKGROUND=(math.pi/16)*(SUBSETS@PORT)
F0=PROB@np.cos(BACKGROUND)
ZSTAR=(12+48*F0)/60
OMEGA=.01*ZSTAR
K=3*ZSTAR*((CHARGES.T*(PROB*np.cos(BACKGROUND)))@CHARGES)
G=-12*ZSTAR*((PROB*np.sin(BACKGROUND))@CHARGES)
COIL=np.zeros(N)
for j in range(-3,4):
    COIL[j]=math.cos(math.pi*j/2)*(.5+.5*math.cos(math.pi*j/4))
TORQUE=np.roll(COIL,1)-COIL
NORM=float(TORQUE@TORQUE)
WORK=IMPULSE**2*NORM/(2*INERTIA)


def first_time(times,signal,thresh):
    i=int(np.flatnonzero(abs(signal)>=thresh)[0])
    a,b=abs(signal[i-1]),abs(signal[i])
    return float(times[i-1]+(times[i]-times[i-1])*(thresh-a)/(b-a))


def harmonic(channel,mixed=True):
    t=np.arange(0.,3501.,1.)
    k=2*math.pi*np.arange(N)/N
    d=np.exp(1j*k)-1
    b=abs(d)**2
    D=np.zeros((N,2,2),complex)
    D[:,0,0]=K[channel,channel]*b/INERTIA
    D[:,1,1]=(60*ZSTAR**2+SPRING*b)/MASS
    D[:,1,0]=mixed*G[channel]*d/math.sqrt(INERTIA*MASS)
    D[:,0,1]=D[:,1,0].conjugate()
    eig,frame=np.linalg.eigh(D)
    freq=np.sqrt(np.maximum(eig,0))
    power=abs(np.fft.fft(TORQUE))**2
    carrier=(np.sinc(freq[:,:,None]*t/math.pi)*t*(abs(frame[:,0,:])**2)[:,:,None]).sum(1)
    def signal(direction):
        return OMEGA*(power*np.exp(1j*direction*DIST*k))@carrier/power.sum()
    pos,neg=signal(1),signal(-1)
    assert max(abs(pos-neg))<1e-12
    return pos.real,t,{'positive_time':first_time(t,pos,.08),'negative_time':first_time(t,neg,.08),
                       'with_abs_readout_error_0p005':[first_time(t,pos,.075),first_time(t,pos,.085)],
                       'q_pi_over_2_omegas':freq[N//4].tolist(),
                       'q_pi_over_2_rotor_weights':(abs(frame[N//4,0,:])**2).tolist()}


def nonlinear(channel,dt):
    a=np.zeros((N,3)); va=np.zeros_like(a)
    s=np.full(N,-math.log(ZSTAR)); vs=np.zeros(N)
    va[:,channel]=IMPULSE/INERTIA*TORQUE
    def force(a,s):
        da=np.roll(a,-1,axis=0)-a
        angles=BACKGROUND+(da@CHARGES.T)/4
        z=np.exp(-s)
        current=12*z[:,None]*((np.sin(angles)*PROB)@CHARGES)
        f_s=60*z*z-12*z-48*z*(np.cos(angles)@PROB)
        f_s+=SPRING*(np.roll(s,1)+np.roll(s,-1)-2*s)
        return (current-np.roll(current,1,axis=0))/INERTIA,f_s/MASS
    aa,ss=force(a,s)
    times=np.arange(0,3200+dt/2,dt)
    signals=np.zeros((2,len(times)))
    max_normal=max_energy=max_strain=0.
    for i in range(1,len(times)):
        a+=dt*va+.5*dt*dt*aa
        s+=dt*vs+.5*dt*dt*ss
        anew,snew=force(a,s)
        va+=.5*dt*(aa+anew)
        vs+=.5*dt*(ss+snew)
        aa,ss=anew,snew
        da=np.roll(a,-1,axis=0)-a
        for side,distance in enumerate((DIST,-DIST)):
            signals[side,i]=OMEGA*INERTIA/(IMPULSE*NORM)*(np.roll(COIL,distance)@da[:,channel])
        if i%max(1,round(20/dt))==0:
            phases=da@CHARGES.T/4
            df=(2*np.sin(BACKGROUND+phases/2)*np.sin(phases/2))@PROB
            z=np.exp(-s)
            energy=(.5*INERTIA*np.sum(va*va)+.5*MASS*(vs@vs)+30*np.sum((z-ZSTAR)**2)
                    +48*(z@df)+.5*SPRING*np.sum((np.roll(s,-1)-s)**2))
            max_energy=max(max_energy,abs(energy/WORK-1))
            max_normal=max(max_normal,float(np.max(abs(da[:,2]))))
            max_strain=max(max_strain,float(np.max(abs(s+math.log(ZSTAR)))))
    return {'plus_time':first_time(times,signals[0],.08),'minus_time':first_time(times,signals[1],.08),
            'energy_relative_error':max_energy,'largest_normal_flux':max_normal,'max_support_motion':max_strain,
            'directional_signal_difference':float(np.max(abs(signals[0]-signals[1])))}


def run():
    rows={}
    for c,name in enumerate(('H','P')):
        _,_,lin=harmonic(c)
        fine=nonlinear(c,.5); coarse=nonlinear(c,1.)
        assert max(abs(fine[k]-coarse[k]) for k in ('plus_time','minus_time'))<.08
        assert fine['largest_normal_flux']<1e-11 and fine['energy_relative_error']<5e-5
        rows[name]={'linear':lin,'nonlinear':fine,'coarse_nonlinear_arrival':coarse['plus_time']}
    assert rows['H']['linear']['with_abs_readout_error_0p005'][0]>rows['P']['linear']['with_abs_readout_error_0p005'][1]
    # Verify zero normal derivative away from the background at independent finite phases.
    for xy in ((.7,-.8),(.1,1.),(-.4,.18)):
        angles=BACKGROUND+CHARGES[:,:2]@xy/4
        assert abs((PROB*np.sin(angles))@CHARGES[:,2])<1e-14
    phases=SUBSETS@PORT*math.pi/16
    delta_normal=ZSTAR/2*FRAME[3,2]*np.sin(phases)
    tag=SUBSETS[:,:3].sum(1)
    eligible=(tag==0)|(tag==3)
    assert np.max(abs(delta_normal[eligible]))<1e-15
    lag=rows['H']['linear']['positive_time']-rows['P']['linear']['positive_time']
    return {'cells':N,'source_receiver_distance':DIST,'initial_impulse':IMPULSE,'initial_energy':WORK,
            'support_equilibrium_z':ZSTAR,'uniform_support_frequency':OMEGA,'rotor_inertia':INERTIA,
            'background_K_diagonal':np.diag(K).tolist(),'strain_to_flux_coupling':G.tolist(),
            'channels':rows,'delete_mixed_derivative_H_time':harmonic(0,False)[2]['positive_time'],
            'simultaneous_arrival_lag_H_minus_P':lag,'lag_in_fourth_clock_cycles':lag/(2*math.pi),
            'matched_two_leg_lag_in_fourth_clock_cycles':2*lag/(2*math.pi),
            'unsorted_clock_branch_normal_force_difference_rms':float(math.sqrt(np.dot(PROB,delta_normal**2))),
            'neutral_class_frequency':1.,'neutral_class_probability':p**4+(1-p)**4,
            'neutral_tag_one_carrier_normal_curvature_difference':ZSTAR*FRAME[3,2]**2/8}


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-9)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3356 nonlinear wavepackets, reciprocal timing and spectator clock passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
