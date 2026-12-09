"""Integer shell projectors, dark mirror field and future voltage filter on the original six cells."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def spectral_key(trace,disc,sign):
    root=math.isqrt(disc)
    if root*root==disc:
        return (trace+sign*root,0,0)
    coeff=1
    squarefree=disc
    for d in range(2,math.isqrt(disc)+1):
        while squarefree%(d*d)==0:
            squarefree//=d*d
            coeff*=d
    return (trace,sign*coeff,squarefree)


def modes():
    # K'=12 C^t diag(1+l/12) C, l_i in {0,1,3,4}. K' eigenvalue divided by 12 gives the squared frequency.
    ltab=[0,1,3,4,3,1]
    groups={}
    mode_count=0
    for kx,ky,kz in itertools.product(range(6),repeat=3):
        if not any((kx,ky,kz)):
            continue
        ls=[ltab[k] for k in (kx,ky,kz)]
        w=[12+x for x in ls]
        diag=[w[(j+1)%3]*ls[(j+2)%3]+w[(j+2)%3]*ls[(j+1)%3] for j in range(3)]
        tr=sum(diag)
        tr2=sum(x*x for x in diag)+2*sum(w[j]**2*ls[(j+1)%3]*ls[(j+2)%3] for j in range(3))
        disc=2*tr2-tr*tr
        assert disc>=0
        proj=1-ls[0]/sum(ls)
        for sign in ((1,) if disc==0 else (-1,1)):
            key=spectral_key(tr,disc,sign)
            val=(key[0]+key[1]*math.sqrt(key[2]))/2
            if disc:
                other=tr-val
                weight=(diag[0]-other*proj)/(val-other)
            else:
                weight=proj
            assert -1e-13 < weight < 1+1e-13
            weight=0. if abs(weight)<1e-14 else weight
            groups.setdefault(key,[]).append((ky,weight/216))
            mode_count+=2 if disc==0 else 1
    assert mode_count==430 and len(groups)==30
    return sorted(groups.items(),key=lambda item:item[0][0]+item[0][1]*math.sqrt(item[0][2]))


def residual(target,columns):
    a=np.asarray(columns).T
    return float(np.linalg.norm(target-a@np.linalg.lstsq(a,target,rcond=1e-12)[0])**2)


def synthesize(freq,T,window,step):
    w=2*math.pi*freq
    dt=step
    centers=(np.arange(round(window/dt))+.5)*dt
    phase=w[:,None]*centers
    bins=dt*np.sinc(w*dt/(2*math.pi))
    matrix=np.concatenate([np.cos(phase)*bins[:,None],np.sin(phase)*bins[:,None]])
    target=np.r_[np.sin(w*T)/w,-2*np.sin(w*T/2)**2/w]
    u,s,vh=np.linalg.svd(matrix,full_matrices=False)
    amps=vh.T@((u.T@target)/s)
    error=float(np.max(abs(matrix@amps-target)))
    assert error*max(w)<1e-7
    return {"bins":len(centers),"condition":float(s[0]/s[-1]),"weight_peak":float(np.max(abs(amps))),
            "weight_L2_squared_ns":float(dt*sum(amps**2)), "dimensionless_angular_moment_residual_lt":1e-7}


def calculate():
    cfg=read(BASE/"independent_inputs.json")
    pp=BASE/cfg["previous"]
    old=read(pp); dev=read(pp.parent/old["neutral"])
    assert dev["cells_per_axis"]==6 and dev["lambda"]==1/12
    e=read(pp.parent/old["e_charge"])["one_e_charge_relative_to_original"]
    geo=read(pp.parent/old["two_e"])
    assert geo["axis"]==0 and geo["positions"]==[[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
    z=geo["z"]*e**2
    oldcount=read(BASE/cfg["previous_count"])
    f0=dev["f0_Hz"]
    h=dev["Planck_Js"]
    kb=dev["Boltzmann_J_per_K"]
    # Longitudinal projector xx, one-cell y offset, plus the original harmonic term.
    zero=1/216
    ell=[0,1,3,4,3,1]
    for k in itertools.product(range(6),repeat=3):
        if any(k):
            zero+=math.cos(math.pi*k[1]/3)*ell[k[0]]/(216*sum(ell[j] for j in k))
    T=1e9/(2*f0*z*zero)
    assert abs(T-oldcount["first_static_pi_time_ns"])<1e-8
    freqs=[]; cm={}
    plus_thermal=0.
    abs_cross=0.
    for key,rows in modes():
        s=math.sqrt((key[0]+key[1]*math.sqrt(key[2]))/24)
        f=f0*s
        freqs.append(f*1e-9)
        th=1/math.tanh(h*f/(2*kb*old["thermal_K"]))
        a=np.sqrt(np.array([weight for _,weight in rows]))
        phase=np.exp(1j*np.pi*np.array([k for k,_ in rows])/3)
        b=a*phase
        c=a*phase.conj()
        odd=(b-c)/2
        plus_thermal+=float(np.sum(a*a*(1+phase.real)))*z*th/(2*s)
        abs_cross+=float(np.sum(a*a*abs(phase.real)))*z/(2*s)
        assert abs(np.vdot(a,b).imag)<1e-13
        assert abs(np.vdot(odd,a))<1e-13
        vals={"full":float(np.vdot(b,b).real),"mirror_odd_lower":float(np.vdot(odd,odd).real),
              "first_only":residual(b,[a]),"first_and_wrong_neighbor":residual(b,[a,c]),
              "first_and_odd_meter":residual(b,[a,odd]),"first_and_true_neighbor":residual(b,[a,b])}
        assert abs(vals["first_only"]-vals["mirror_odd_lower"]-vals["first_and_odd_meter"])<1e-13
        for name,value in vals.items():
            cm.setdefault(name,[]).append(value*z*th/(2*s))
    freq=np.array(freqs)
    w=2*np.pi*freq
    begin,end=cfg["start_late_bound_ns"],cfg["gate_horizon_ns"]
    tg=np.linspace(begin,end,round((end-begin)/cfg["time_step_ns"])+1)
    rows={}
    for name,coef in cm.items():
        coef=np.array(coef)
        logV=float((1-np.cos(w*T))@coef)
        best=1e50; arg=None
        for j in range(0,len(tg),8192):
            times=tg[j:j+8192]
            curve=(1-np.cos(times[:,None]*w))@coef
            m=int(curve.argmin())
            if curve[m]<best:
                best, arg=curve[m],times[m]
        lip=float(w@coef)
        safe=max(0.,float(best)-.5*lip*(tg[1]-tg[0])-cfg["floating_guard_log_visibility"])
        rows[name]={"first_log_inverse_visibility":logV,"first_phase_variance_rad2":2*logV,
                    "first_min_phase_error":-math.expm1(-logV)/2,
                    "late_best_grid_time_ns":float(arg) if best>1e-20 else None,
                    "late_continuous_log_inverse_visibility_floor":safe,"late_continuous_min_phase_error":-math.expm1(-safe)/2}
    assert abs(math.exp(-rows["full"]["first_log_inverse_visibility"])-oldcount["single_e_nominal_ramsey_visibility"])<1e-8
    assert rows["first_and_wrong_neighbor"]["late_continuous_min_phase_error"] > .001
    assert rows["first_and_true_neighbor"]["first_phase_variance_rad2"]<1e-20
    one_vis=math.exp(-2*sum(cm['full']))
    sum_vis=math.exp(-4*plus_thermal)
    ref_overlap=(1+2*one_vis+sum_vis)/4
    joint_distance=math.sqrt(1-ref_overlap**2)
    early_phase=math.pi*begin/T+2*abs_cross
    assert early_phase<math.pi
    early_error=(1-math.sin(early_phase/2))/2-joint_distance
    assert early_error>.10
    delay=cfg["example_clock_shift_ps"]*.001
    mismatch=math.sqrt(float(2*np.array(cm["full"])@((1-np.cos(w*T))*4*np.sin(w*delay/2)**2)))
    filters={}
    for length in cfg["future_windows_ns"]:
        item=synthesize(freq,T,length,cfg["pickup_time_bin_ps"]*.001)
        sdot=cfg["target_noise_rad"]**2/item["weight_L2_squared_ns"]
        item["white_phase_velocity_noise_two_sided_rad2_per_ns_limit"]=sdot
        item["white_voltage_noise_two_sided_V_per_sqrt_Hz_limit"]=h/(2*np.pi*cfg["charge_C"])*math.sqrt(sdot*1e9)
        filters[str(length)]=item
    return {"transverse_modes":430,"exact_frequency_groups":len(freq),"first_wait_ns":T,
            "band_GHz":[float(freq[0]),float(freq[-1])],"least_frequency_separation_MHz":float(min(np.diff(freq))*1000),
            "first_ns_even_with_arbitrary_field_measurement_and_local_unitaries":{
               "reference_joint_overlap_floor":ref_overlap,"joint_distance_ceiling":joint_distance,
               "controlled_phase_magnitude_ceiling_rad":early_phase,"graph_state_trace_distance_floor":early_error},
            "reachable_subspace_checks":rows,"future_voltage_weights_by_window_ns":filters,
            "thermal_generator_rms_mismatch_if_common_clock_shift_rad":mismatch}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-17)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    args=cmd.parse_args()
    out=calculate()
    if args.check:
        assert equal(out,read(BASE/"independent_results.json"))
        print("3818 exact mirror-odd field, wrong second port and future filtered voltages reproduced")
    else:
        (BASE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
