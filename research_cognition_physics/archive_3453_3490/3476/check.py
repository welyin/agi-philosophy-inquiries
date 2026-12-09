"""A physical two-role shift, finite-spin echoes and the two archived neutral pair lines."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
MASSES=json.loads((HERE/P["masses_645"]).read_text(encoding="utf-8"))["same_spectrum_thermal_stress"]["original_masses"]
J,TAU,S=P["J"],P["tau"],P["S"]
K=2*math.pi*P["ring_momentum_index"]/P["ring_sites"]
EL,EH=[2*x for x in MASSES[-2:]]
TRANSITIONS={"L":(0.,EL),"H":(0.,EH),"L_when_H":(EH,EL+EH),"H_when_L":(EL,EH+EL)}


def frozen(e,angle):
    return -2*J*math.cos(angle-TAU*e)


def step_overlap(a,b,angle,t,spin):
    u=J*t/spin
    return complex(1-2*(math.sin(u)*math.sin(TAU*(b-a)/2))**2,
                   math.sin(u)*math.cos(u)*(math.cos(angle-TAU*b)-math.cos(angle-TAU*a)))


def transfer(e,kphi,t,spin):
    return -spin*math.sin(kphi-TAU*e)*math.sin(2*J*t/spin)


def record(phi):
    angle=K+phi
    gaps={tag:frozen(b,angle)-frozen(a,angle) for tag,(a,b) in TRANSITIONS.items()}
    shift=gaps["L_when_H"]-gaps["L"]
    expected=8*J*math.cos(angle-TAU*(EL+EH)/2)*math.sin(TAU*EL/2)*math.sin(TAU*EH/2)
    assert abs(shift-expected)<1e-14 and abs(shift-gaps["H_when_L"]+gaps["H"])<1e-12
    times=[]
    for t in P["times"]:
        lines={}
        for tag,(a,b) in TRANSITIONS.items():
            amp=step_overlap(a,b,angle,t,S)
            mixture=sum(w*step_overlap(a,b,angle+2*math.pi*j/P["ring_sites"],t,S)**(2*S)
                        for j,w in zip((-1,0,1),P["band_packet_probabilities"]))
            lines[tag]={"tracked_phase_rate":-2*S*np.angle(amp)/t,"visibility":abs(amp)**(2*S),
                        "three_momentum_visibility":abs(mixture)}
        times.append({"time":t,"Ramsey":lines,"mean_transfer_vac_light_heavy_both":
                      [transfer(e,angle,t,S) for e in (0.,EL,EH,EL+EH)]})
    h=1.e-7
    t=P["times"][1]
    differential=-2*S*np.angle(step_overlap(EL,EL+h,angle,t,S))/h
    assert abs(differential-TAU*transfer(EL,angle,t,S))<3e-7
    return {"initial_gaps":gaps,"initial_slopes_per_original_gap":{k:v/(TRANSITIONS[k][1]-TRANSITIONS[k][0]) for k,v in gaps.items()},
            "double_difference":shift,"spectator_blind_H_from_L":gaps["L"]*EH/EL,
            "finite_spin":times,"differential_time_at_light_E":differential}


def verify_matrix():
    spin=P["matrix_check_spin"]
    m=np.arange(-spin,spin+1)
    up=np.diag(np.sqrt((spin-m[:-1])*(spin+m[:-1]+1))/spin,-1)
    state=np.sqrt(np.array([math.comb(2*spin,int(x+spin)) for x in m],float))/2**spin
    angle=K+P["angles"][1]
    t=3.2
    states=[]
    for e in (0.,EH):
        hop=np.exp(1j*(angle-TAU*e))*up
        eig,vec=np.linalg.eigh(-J*(hop+hop.conj().T))
        assert np.max(abs(eig-2*J*m/spin))<1e-13
        wave=vec@(np.exp(-1j*eig*t)*(vec.conj().T@state))
        assert abs((abs(wave)**2)@m-transfer(e,angle,t,spin))<1e-12
        states.append(wave)
    amp=np.vdot(*states)
    assert abs(amp-step_overlap(0.,EH,angle,t,spin)**(2*spin))<1e-12
    # A tag on one definite site is uniform in k. Pair opposite ring momenta independently.
    local=sum(step_overlap(0.,EH,angle+2*math.pi*j/P["ring_sites"],t,spin)**(2*spin)
              for j in range(P["ring_sites"]))/P["ring_sites"]
    assert abs(local.imag)<1e-13
    return {"spin":spin,"time":t,"diagonalized_echo":[amp.real,amp.imag],
            "localized_ring_echo":[local.real,local.imag]}


def run():
    return {"neutral_pair_gaps":[EL,EH],"k":K,"phase_for_zero_spectator_shift":TAU*(EL+EH)/2,
            "spin_recurrence_time":math.pi*S/J,"angles":{str(p):record(p) for p in P["angles"]},
            "finite_matrix":verify_matrix()}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=3e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=run()
    target=HERE/"results.json"
    if p.parse_args().check:
        assert close(data,json.loads(target.read_text(encoding="utf-8")))
        print("3476 OK: archived neutral gaps, finite-spin recurrence, material recoil and Ramsey time")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
