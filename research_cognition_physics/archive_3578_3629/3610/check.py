"""Local torsional modes, controlled momentum transfer, and compact common-angle revival."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def mechanics(omega,middle_error=0.):
    masses=CFG["endpoint_inertia"]*np.array(CFG["inertia_ratios"])
    masses[len(masses)//2]*=1+middle_error
    springs=CFG["endpoint_inertia"]*omega**2*np.array(CFG["spring_ratios"])
    incidence=np.diff(np.eye(len(masses)),axis=0)
    potential=incidence.T@(springs[:,None]*incidence)
    root=np.sqrt(masses)
    ev,v=np.linalg.eigh(potential/root[:,None]/root[None,:])
    assert abs(ev[0])<1e-12 and np.all(ev[1:]>0)
    w=np.sqrt(np.maximum(ev,0.))
    w[0]=0.
    mode=v/root[:,None]
    return masses,springs,potential,w,mode


def zero_character(angle):
    grid=np.arange(-100,101)
    p=np.exp(-.5*(grid/CFG["compact_momentum_width"])**2)
    p=p/p.sum()
    return abs(np.dot(p,np.exp(-1j*angle*grid)))


def response(t,mechan,receiver=1):
    masses,springs,potential,w,h=mechan
    a=CFG["deposit"]
    end=CFG["endpoint_inertia"]
    c=np.cos(w*t)
    sinint=t*np.sinc(w*t/np.pi)
    angular=masses*(h@(a*h[0]*c))
    angles=h@(a*h[0]*sinint)
    retarded=np.dot(h[-1]*h[0],sinint)
    qmode=1j*(a*h[0,1:]-receiver*h[-1,1:]*np.exp(1j*w[1:]*t))/np.sqrt(2*w[1:])
    rel_energy=np.dot(w[1:],abs(qmode)**2)
    per_mode=.5*abs(qmode)**2/np.tanh(CFG["beta_relative"]*w[1:]/2)
    energy_sum=angular@np.diag(1/masses)@angular/2+angles@potential@angles/2
    assert abs(sum(angular)-a)<1e-10 and abs(energy_sum-a*a/(2*end))<1e-9
    work_mech=receiver**2/(2*masses[-1])-receiver*angular[-1]/masses[-1]
    total_delta=a*a/(2*masses[0])+work_mech
    assert abs(total_delta-rel_energy-(a-receiver)**2/(2*masses.sum()))<1e-11
    disp=a*t/masses.sum()
    return dict(time=t,right_angular=angular[-1],left_angular=angular[0],right_angle=angles[-1],
                common_extra_angle=disp,relative_angle_end_difference=angles[-1]-angles[0],
                retarded=retarded,right_torque=-(potential@angles)[-1],
                work_receiver_mechanical=work_mech,receiver_work_minus_blank=-receiver*angular[-1]/end,
                final_relative_excitation_energy=rel_energy,relative_overlap=np.exp(-sum(per_mode)),
                total_overlap_equal_steps=zero_character(disp)*np.exp(-sum(per_mode)) if a==receiver else None)


def rk_check(mechan,t):
    masses,springs,pot,w,h=mechan
    count=len(masses)
    a=np.block([[np.zeros_like(pot),np.diag(1/masses)],[-pot,np.zeros_like(pot)]])
    y=np.zeros(2*count)
    y[count]=CFG["deposit"]
    dt=t/600.
    for _ in range(600):
        k1=a@y
        k2=a@(y+dt*k1/2)
        k3=a@(y+dt*k2/2)
        k4=a@(y+dt*k3)
        y+=dt*(k1+2*k2+2*k3+k4)/6
    return y


def four_pulse(mechan,t,period,a=1,b=2):
    masses,_,_,freq,h=mechan
    times=np.array([0.,t,period,period+t])
    ends=np.array([0,-1,0,-1])
    def history(a,b):
        kicks=np.array([a,b,-a,-b])
        phase=0.
        for j in range(4):
            for i in range(j):
                dt=times[j]-times[i]
                d=np.dot(h[ends[j]]*h[ends[i]],dt*np.sinc(freq*dt/np.pi))
                phase+=.5*kicks[i]*kicks[j]*d
        excited=sum(kick*h[site,1:]*np.exp(1j*freq[1:]*time) for kick,site,time in zip(kicks,ends,times))
        assert np.max(abs(excited))<1e-11
        return phase
    mixed=history(a,b)-history(a,0)-history(0,b)
    d=np.dot(h[-1]*h[0],t*np.sinc(freq*t/np.pi))
    assert abs(mixed-a*b*(d-period/masses.sum()))<1e-10
    return dict(time_between_loads=t,recovery_period=period,retarded=d,mixed_phase=mixed,
                principal_phase=np.angle(np.exp(1j*mixed)),
                compact_angle_per_unit=period/masses.sum())


def compute():
    omega=CFG["omega0"]; one=mechanics(omega); mirror=np.pi/omega
    mass,spring,_,freq,h=one
    assert np.allclose(freq,np.arange(5)*omega,atol=1e-12)
    assert np.allclose(h[-1],h[0]*(-1.)**np.arange(5))
    rows=[response(t*mirror,one) for t in CFG["fractions_of_mirror"]]
    for row in rows:
        assert abs(row["right_angular"]-np.sin(omega*row["time"]/2)**8)<1e-12
        assert abs(row["left_angular"]-np.cos(omega*row["time"]/2)**8)<1e-12
    test=rk_check(one,.75*mirror)
    assert abs(test[-1]-response(.75*mirror,one)["right_angular"])<1e-8
    changed=mechanics(omega,CFG["middle_inertia_error"])
    responses=[response(mirror,one,step) for step in CFG["receiver_steps"]]
    for row,gap in zip(responses,CFG["receiver_gaps"]):
        row["total_receiver_gate_work"]=gap+row["work_receiver_mechanical"]
    tuned_omega=CFG["tuned_omega_times_total_inertia"]/mass.sum()
    tuned=mechanics(tuned_omega)
    tm=np.pi/tuned_omega
    turn=73*tm
    full=2*turn
    compare=response(turn,tuned)
    assert abs(compare["total_overlap_equal_steps"]-1)<1e-11
    # T through which the pulse-clock resource can be exchanged for one whole common turn.
    reports=[four_pulse(tuned,x*tm,full) for x in [.5,1.,17.]]
    bmax=CFG["initial_mean_energy_bound"]
    def increment(energy,step):
        return (np.sqrt(energy)+step/np.sqrt(2*mass[0]))**2
    def gate_error(energy,step):
        return np.pi*CFG["pulse_length"]/4*(step*np.sqrt(2*energy/mass[0])+1.5*step**2/mass[0])
    energy=bmax; eps=0.
    for kick in [1,2,1,2]:
        eps+=gate_error(energy,kick)
        energy=increment(energy,kick)
    threshold={str(f):2*np.arcsin(f**(1/8))/omega for f in [.01,.1,.5,.9]}
    strain_modes=np.diff(h[:,1:],axis=0)
    thermal_var=np.sum(strain_modes**2/(2*freq[1:]*np.tanh(CFG["beta_relative"]*freq[1:]/2)),axis=1)
    max_kick_twist=np.max(np.sum(abs(strain_modes*h[0,1:])/freq[1:],axis=1))
    thermal_energy=np.sum(freq[1:]/(2*np.tanh(CFG["beta_relative"]*freq[1:]/2)))
    preparation_energy=thermal_energy+CFG["compact_momentum_width"]**2/(2*mass.sum())
    assert preparation_energy<bmax
    return dict(masses=mass.tolist(),springs=spring.tolist(),frequencies=freq.tolist(),
                endpoint_weights=(mass[0]*h[0]**2).tolist(),total_inertia=mass.sum(),
                mirror_time=mirror,arrival_threshold_times=threshold,nominal=rows,
                perturbed_at_nominal_time=response(mirror,changed),perturbed_frequencies=changed[3].tolist(),
                different_receivers=responses,source_gate_work=-CFG["source_gap"]+1/(2*mass[0]),
                tuned_fundamental=tuned_omega,tuned_long_transfer=compare,controlled_phase_samples=reports,
                max_bond_thermal_rms=np.sqrt(max(thermal_var)),one_kick_mean_twist_bound=max_kick_twist,
                initial_preparation_energy=preparation_energy,
                four_finite_gate_norm_error_bound=eps,local_integrator_error=abs(test[-1]-response(.75*mirror,one)["right_angular"]))


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float("%.12g"%x) if abs(x)>1e-13 else 0.
    return x


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return abs(a-b)<2e-9*(1+abs(b))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    data=clean(compute())
    path=HERE/"results.json"
    if opts.check:
        assert same(data,json.loads(path.read_text(encoding="utf-8")))
        print("3610 check passed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
