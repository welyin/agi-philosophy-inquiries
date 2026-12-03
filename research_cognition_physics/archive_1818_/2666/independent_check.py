"""A pure-pressure cycle measures finite stiffness, work and a retarded holdout."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def collision_calibration():
    e,p = Fraction(5,4),Fraction(3,4)
    beta,gamma = Fraction(3,5),Fraction(5,4)
    patterns = [[(p,0),(-p,0)],[(0,p),(0,-p)]]
    values = []
    for pattern in patterns:
        rows=[]
        for x,y in pattern:
            energy,px = gamma*(e+beta*x),gamma*(x+beta*e)
            assert energy**2-px**2-y**2==1
            rows.append((energy,px,(px**2+y**2)/(2*energy)))
        values.append([sum(row) for row in zip(*rows)])
    assert values[0][:2]==values[1][:2]
    increment=values[1][2]-values[0][2]
    assert increment==Fraction(81,850)
    return {"pair_energy":str(values[0][0]),"pair_momentum":str(values[0][1]),
            "pressure_change_per_orientation_averaged_pair":str(increment)}


def protocol(period,cycles,mu,w0,damping,amplitude,steps_per_cycle):
    state = np.zeros(4)
    dt = period/steps_per_cycle
    def deriv(t,y):
        x,v = y[:2]
        force = amplitude*np.sin(np.pi*t/period)**2
        return np.array([v,force/mu-2*damping*v-w0**2*x,
                         force*v,2*mu*damping*v*v])
    for i in range(cycles*steps_per_cycle):
        t = i*dt
        k1 = deriv(t,state)
        k2 = deriv(t+dt/2,state+dt*k1/2)
        k3 = deriv(t+dt/2,state+dt*k2/2)
        k4 = deriv(t+dt,state+dt*k3)
        state += dt*(k1+2*k2+2*k3+k4)/6
    x,v,work,heat = state
    energy = mu*(v*v+w0*w0*x*x)/2
    assert abs(energy+heat-work)<2e-8
    return state,energy


def run():
    K,mu,k = 16.,64.,1.
    omega = np.sqrt(K/mu)*k
    T = 2*np.pi/omega
    e1 = np.pi**2/(8*K*k*k)
    histories = []
    for cycles in [1,3]:
        state,energy = protocol(T,cycles,mu,omega,0.,1.,1024)
        assert abs(energy-e1*cycles**2)<5e-9
        histories.append([cycles,energy,state[2],state[3]])
    eps,decay,detune = .01,.04/T,.03/T
    wd = omega+detune
    w0 = np.hypot(wd,decay)
    state,energy = protocol(T,1,mu,w0,decay,.98,1024)
    # Integral of the absolute difference .02 sin² is exactly eps*T.
    reduced = .25-eps-(decay+abs(wd-omega))*T/4
    lower = T*T*reduced**2/(2*mu*(1+decay/w0))
    assert energy > lower > .05
    coarse,e_coarse = protocol(T,1,mu,w0,decay,.98,512)
    assert max(abs(state-coarse))<1e-8
    assert abs(e_coarse-energy)<1e-8
    eta = np.diag([-1.,1.,1.,1.])
    conserved = np.diag([0.,1.,1.,0.])
    reversed_stress = conserved - eta*np.sum(eta*conserved)/2
    assert reversed_stress[1,1]==reversed_stress[2,2]==0.
    # At fixed calibrated source coupling and minimum response time, a density switch costs motion.
    cmax,time,coordinate_error = .5,6.,.01
    target_phi = (1+.75/K)/k**2
    kinetic_floor = (K/cmax**2)*(target_phi-coordinate_error)**2/(2*time**2)
    return dict(collision=collision_calibration(),norm_mode_k=k,mode_inertia=mu,stiffness=K,
                reference_period=round(T,10),static_pressure_extra=1/K,
                heldout_gr_pressure_readout=0,
                lossless_cycles_energy_work_heat=np.round(histories,10).tolist(),
                robust_cycle_energy=round(energy,10),robust_cycle_heat=round(state[3],10),
                robust_cycle_work=round(state[2],10),certified_conditional_energy_floor=round(lower,10),
                step_512_vs_1024_energy=round(abs(e_coarse-energy),12),
                density_switch_speed_cap=cmax,density_switch_time=time,
                density_switch_coordinate_tolerance=coordinate_error,
                density_switch_peak_kinetic_energy_floor=round(kinetic_floor,10))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    content=json.dumps(run(),indent=2)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=json.loads(content):
            raise SystemExit("stored result differs")
    else:
        path.write_text(content,encoding="utf-8")
    print("2666 independent PASS",hashlib.sha256(content.encode()).hexdigest()[:12])
