"""Two finite Raman pulses, exact recoil bookkeeping and an a posteriori oscillator tail."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def sign_matrix(n):
    vals=np.zeros(n+1)
    vals[0]=math.pi**(-.25)
    for i in range(2,n+1,2):
        vals[i]=-math.sqrt((i-1)/i)*vals[i-2]
    deriv=np.zeros(n)
    for i in range(1,n):
        deriv[i]=math.sqrt(2*i)*vals[i-1]
    sign=np.zeros((n,n))
    for i in range(n):
        for k in range(i):
            sign[i,k]=sign[k,i]=(vals[i]*deriv[k]-deriv[i]*vals[k])/(k-i)
    assert max(abs(np.linalg.eigvalsh(sign)))<1+1e-12
    return sign


def operators(cfg,eta,j,k,mu,omega):
    n=cfg["oscillator_number_states"]
    b=np.diag(np.sqrt(np.arange(1,n)),1)
    pos=(b+b.T)/math.sqrt(2*mu*omega)
    mom=1j*(b.T-b)*math.sqrt(mu*omega/2)
    bare=np.diag(omega*np.arange(n))
    d=eta*k
    boosted=bare+d*mom/mu+d*d/(2*mu)*np.eye(n)
    idle=np.zeros((2*n,2*n),complex)
    idle[:n,:n]=bare; idle[n:,n:]=boosted
    tap=np.zeros_like(idle)
    tap[:n,n:]=-j*np.eye(n);tap[n:,:n]=-j*np.eye(n)
    parts=[np.linalg.eigh(idle),np.linalg.eigh(idle+tap)]
    return n,pos,mom,idle,tap,parts


def evolve(psi,spec,t,tail_rate):
    e,v=spec
    a=v.conj().T@psi
    # Only physical row3 in the top retained number state couples past the cut.
    defect=abs(t)*tail_rate*(abs(v[-1,:])*abs(a)).sum()
    end=v@(np.exp(-1j*t*e)*a)
    return end,float(defect)


def state_rows(cfg,name,eta,j,k,mu,omega,r,qhot):
    n,x,mom,idle,tap,spec=operators(cfg,eta,j,k,mu,omega)
    gtop=abs(eta*k)*math.sqrt(omega*n/(2*mu))
    ptime=cfg["two_raman_pulses_area_over_pi"]*math.pi/j
    psi=np.zeros(2*n,complex);psi[0]=1
    pulse,first_tail=evolve(psi,spec[1],ptime,gtop)
    sign=sign_matrix(n)
    entries={}
    qa=lambda a,h:float(np.vdot(a,h@a).real)
    for fraction in cfg["hold_in_spring_periods"]:
        hold=2*math.pi*fraction/omega
        relaxed,second_tail=evolve(pulse,spec[0],hold,gtop)
        final,third_tail=evolve(relaxed,spec[1],ptime,gtop)
        for recombined,target,tail in [(False,relaxed,first_tail+second_tail),
                                        (True,final,first_tail+second_tail+third_tail)]:
            if not recombined and fraction!=cfg["first_read_without_recombination"]:
                continue
            lower,upper=target[:n],target[n:]
            p3=float(np.vdot(upper,upper).real)
            z3=qa(upper,sign)
            ppos3=(p3+z3)/2
            allsign=r*(qa(lower,sign)+z3)
            qt=qhot*r*p3
            qs=qhot*r*z3
            switches=-qa(pulse,tap)
            if recombined:
                switches+=qa(relaxed,tap)-qa(final,tap)
            energy=qa(target,idle)
            assert abs(switches-energy)<2e-12
            count=2 if recombined else 1
            gen_duration=count*ptime
            dyn=(gen_duration*cfg["pulse_plus_recoil_generator_error_on_certified_sector"]+
                 hold*cfg["dark_generator_error_on_certified_sector"]+
                 count*cfg["duration_error_per_pulse"]*max(abs(spec[1][0]))+
                 cfg["spring_phase_timing_error"]*max(abs(spec[0][0]))/omega)
            model_trace=cfg["preparation_trace_error_including_transfer"]+dyn+tail
            entries[f"{fraction:.2f}/"+("two" if recombined else "one")]=dict(
                duration=hold+gen_duration, conditional_row3=p3,
                conditional_row3_and_positive_extension=ppos3,
                all_launches_sign_mean=allsign, cold_heat=qt, signed_joint_heat=qs,
                measured_heat_signed_covariance=qs-qt*allsign,
                all_launches_row3_and_positive_extension=r*ppos3,
                support_total_impulse=r*k*p3, mean_switch_work=r*switches,
                mean_relative_mechanical_bare_energy_gain=r*energy,
                mean_relative_extension=r*(qa(lower,x)+qa(upper,x)),
                truncated_state_vector_error=tail,
                conditional_model_trace_error=model_trace)
    return entries


def calculate(cfg):
    prior=load(cfg["upstream"])
    fe=load(cfg["arrival_error_source"])["baseline"]["3"]
    heat_setup=load(cfg["thermal_inputs"])
    mass=load(cfg["original_mass_source"])["support_mass"]
    anchor=cfg["added_reference_mass"]
    mu=mass*anchor/(mass+anchor)
    omega=cfg["spring_angular_frequency"]
    j=prior["hopping"];k=prior["recoil_per_transferred_photon_pair"]
    r=prior["all_run_feeder_weight"]; qhot=prior["energy_per_occupied_cold_sink"]
    assert anchor==mass
    cases={}
    up=fe["probability_halfwidth"]
    beta=heat_setup["preparation_betas"]
    gap=heat_setup["label_gap"];dg=heat_setup["thermal_gap_error"];db=heat_setup["beta_error"]
    herr=dg+(gap+dg)*sum(((gap+dg)*db+b*dg)/4 for b in beta)
    stat=math.sqrt(math.log(2*cfg["simultaneous"]/cfg["family_failure"])/(2*cfg["shots_per_setting"]))
    for name,eta in cfg["mounts"].items():
        runs=state_rows(cfg,name,eta,j,k,mu,omega,r,qhot)
        for row in runs.values():
            op=(up+2*(r+up)*row["conditional_model_trace_error"])
            row["heat_or_signed_heat_halfwidth"]=float(qhot*op+(r+up)*herr+
                2*(gap+dg)*stat+cfg["thermal_and_signed_observable_readout_bias"])
            # Projection probabilities, unlike signed heat per shot, have sampling range 1.
            row["joint_port_halfwidth"]=float(op+stat+cfg["thermal_and_signed_observable_readout_bias"])
        cases[name]=runs
    a,b,z=cases.values()
    for key in a:
        for attr in ["cold_heat","support_total_impulse","mean_switch_work"]:
            assert abs(a[key][attr]-b[key][attr])<1e-12
        assert abs(a[key]["signed_joint_heat"]+b[key]["signed_joint_heat"])<1e-12
        assert a[key]["truncated_state_vector_error"]<1e-8
    assert abs(z["1.00/two"]["cold_heat"]-z["0.50/two"]["cold_heat"])<1e-12
    for mode in ["0.25/one","0.25/two"]:
        assert abs(a[mode]["signed_joint_heat"])>a[mode]["heat_or_signed_heat_halfwidth"]
    assert abs(a["1.00/two"]["cold_heat"]-a["0.50/two"]["cold_heat"])>(
        a["1.00/two"]["heat_or_signed_heat_halfwidth"]+a["0.50/two"]["heat_or_signed_heat_halfwidth"])
    return dict(reduced_mass=mu,spring_constant=mu*omega**2,period=2*math.pi/omega,
                equilibrium_rms=1/math.sqrt(2*mu*omega),relative_lamb_dicke_squared=(k/2)**2/(2*mu*omega),
                total_momentum_at_input=-k/2,raman_pulse_duration=math.pi/(4*j),all_cases=cases)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else:
        assert math.isclose(a,b,rel_tol=5e-10,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate(load("inputs.json"))
    p=HERE/"results.json"
    if args.write:
        p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        compare(out,load("results.json"))
        print("2966 real relative-mode, recoil-heat coincidence, spring echo and cutoff checked")
