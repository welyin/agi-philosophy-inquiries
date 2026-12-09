"""Common bridge transfers and finite-mass two-axis recoil in a four-hop loop."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=(1+1/math.sqrt(3))/2
ANGLE=math.pi/4*np.array([2,-1,-1,0])
OCC=np.array(list(itertools.product((0,1),repeat=4)))
N=OCC.sum(1)
PROB=P**N*(1-P)**(4-N)
MU,OMEGA,KICK,WIDTH,THERMAL=10.,.5,1.,.02,.25


def edge(shift):
    J=math.sqrt(18)
    rows=[]
    for n in range(5):
        delta=16+shift*(n-2)
        h=np.array([[0.,-J,0],[-J,delta,-J],[0,-J,0]])
        e,v=np.linalg.eigh(h)
        U=(v*np.exp(-.5j*math.pi*e))@v.conj().T
        rows.append({'N_a':n,'bridge_detuning':delta,'odd_even_half_gap':float(-e[0]/2),
                     'arrive_probability':float(abs(U[2,0])**2),
                     'remaining_on_bridge':float(abs(U[1,0])**2)})
    return rows


def response(u):
    # u = Omega * center-to-center spacing. Four force pulses have signs +x,+y,-x,-y.
    x=OMEGA*WIDTH
    recoil=KICK**2/(2*MU*OMEGA)
    form=np.sinc(x/(2*math.pi))
    displacement2=8*recoil*N**2*form**2*math.sin(u)**2
    # Finite-pulse self phases plus opposite-kick Weyl phases, on both axes.
    phase=4*recoil*N**2*(x-math.sin(x))/x**2-2*recoil*N**2*form**2*math.sin(2*u)
    overlap=np.exp(-(.5+THERMAL)*displacement2+1j*phase)
    amplitudes=[np.dot(PROB,overlap*np.exp(1j*sign*(OCC@ANGLE))) for sign in (1,-1,0)]
    probabilities=[float((1+a.imag)/2) for a in amplitudes]
    mean_n2=float(np.dot(PROB,N**2))
    return {'omega_times_spacing':u,'spacing':u/OMEGA,'P_plus_X':probabilities[0],
            'P_minus_X':probabilities[1],'P_zero_X':probabilities[2],
            'signed_reversal_difference':probabilities[0]-probabilities[1],
            'signal_arm_post_work':float(OMEGA*np.dot(PROB,displacement2)),
            'signal_arm_energy_after_second_pulse_above_thermal':2*OMEGA*recoil*form**2*mean_n2}


def check_phase(u):
    # Independent integration of the interaction-picture drive as many short kicks.
    n=3; steps=400
    total=[]
    for axis in (0,1):
        alpha=0j; phase=0.
        for j in (axis,axis+2):
            sign=1 if j<2 else -1
            for s in range(steps):
                time=j*u/OMEGA+((s+.5)/steps-.5)*WIDTH
                part=1j*sign*KICK*n*np.exp(1j*OMEGA*time)/(steps*math.sqrt(2*MU*OMEGA))
                phase+=(part*alpha.conjugate()).imag
                alpha+=part
        total.append((abs(alpha)**2,phase))
    x=OMEGA*WIDTH
    scale=KICK**2*n**2/(2*MU*OMEGA)
    form=np.sinc(x/(2*math.pi))
    expect=[8*scale*form**2*math.sin(u)**2,
            4*scale*(x-math.sin(x))/x**2-2*scale*form**2*math.sin(2*u)]
    assert np.allclose(np.sum(total,axis=0),expect,rtol=1e-7,atol=6e-8)


def run():
    ideal=float(np.dot(PROB,np.sin(OCC@ANGLE)))
    neutral=edge(0); loaded=edge(2)
    assert all(abs(r['arrive_probability']-1)<1e-13 for r in neutral)
    central=response(math.pi)
    away=response(math.pi/2)
    assert abs(central['signed_reversal_difference']-ideal)<2e-6
    assert away['signed_reversal_difference']<0
    for u in (math.pi,math.pi/2,math.pi+.01):
        check_phase(u)
    x=OMEGA*WIDTH
    recoil=KICK**2/(2*MU*OMEGA)
    jitter=.01
    damp=(THERMAL+.5)*8*recoil*N**2*jitter**2
    beta=recoil*N**2*(4*(x-math.sin(x))/x**2+4*jitter)
    systematic=float(np.dot(PROB,abs(np.sin(OCC@ANGLE))*(damp+beta**2/2)))
    lower=ideal-systematic
    # Hoeffding for the difference of two independent Bernoulli means; N shots per sign.
    shots=math.ceil(math.log(2/.01)/lower**2)
    grid=np.linspace(-jitter,jitter,201)
    samples=[response(math.pi+d) for d in grid]
    lipschitz=.5*float(np.dot(PROB,N**2))*recoil*(8*(THERMAL+.5)*2*jitter+4)
    unpaired_lower=(min(a['P_plus_X'] for a in samples)-max(a['P_minus_X'] for a in samples)
                    -lipschitz*(grid[1]-grid[0]))
    assert unpaired_lower>.0045
    return {'source_angle':ANGLE.tolist(),'branch_p':P,'mu':MU,'omega':OMEGA,'pulse_width':WIDTH,
            'each_unit_load_impulse':KICK,'thermal_occupation_per_axis':THERMAL,
            'ideal_P_plus_X':(1+ideal)/2,'ideal_signed_reversal_difference':ideal,
            'edge_gate_duration':math.pi/2,'common_bridge':neutral,'load_dependent_bridge':loaded,
            'echo':central,'off_echo':away,'echo_minus_jitter':response(math.pi-jitter),
            'echo_plus_jitter':response(math.pi+jitter),'bounded_phase_timing_error':jitter,
            'matched_timing_reversal_difference_error_bound':systematic,'matched_shots_per_source_at_99_percent':shots,
            'unpaired_timing_probability_lipschitz':lipschitz,'unpaired_difference_lower_bound':unpaired_lower,
            'unpaired_shots_per_source_at_99_percent':math.ceil(math.log(2/.01)/unpaired_lower**2)}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3352 common transport and recoil echo passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
