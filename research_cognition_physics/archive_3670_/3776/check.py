"""Finite, detailed-balance work and memory during the same measured stroke."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def per_stroke(frequencies,peq,decay):
    """Rigorous time-step enclosure for dp/dt=Gamma*(peq(t)-p(t))."""
    lo=hi=peq[0]
    wlo=whi=0.
    for i in range(len(peq)-1):
        low,high=sorted((peq[i],peq[i+1]))
        nlo=lo*decay+low*(1-decay)
        nhi=hi*decay+high*(1-decay)
        df=frequencies[i+1]-frequencies[i]
        bounds=sorted((min(lo,nlo)*df,max(hi,nhi)*df))
        wlo+=bounds[0]
        whi+=bounds[1]
        lo,hi=nlo,nhi
    return (wlo,whi), (lo,hi)


def calc(d):
    old=read(d["odd_force"])
    base=read("../3692/inputs.json")
    split=read(d["split"])
    h,k=base["Planck_Js"],base["Boltzmann_J_per_K"]
    T=d["temperature_K"]
    beta=h/(k*T)
    f0=read("../3757/results.json")["marker_gap_Hz"]
    df=old["hidden_marker_gap_shift_per_strain_Hz"]*.1
    D=base["length_unit_m"]*.1
    N=d["numeric_steps"]
    f=[f0-.5*df*math.cos(math.pi*i/N) for i in range(N+1)]
    p=[1/(1+math.exp(beta*x)) for x in f]
    equilibrium=math.log((1+math.exp(-beta*f[0]))/(1+math.exp(-beta*f[-1])))/beta
    gamma=d["recovery_rate_s"]
    lower=d["recovery_rate_uniform_lower_s"]
    upper=d["recovery_rate_uniform_upper_s"]
    eps=d["endpoint_ready_probability_halfwidth"]
    goal=d["per_direction_marker_work_bias_budget_Hz"]
    overhead=read(d["gate"])["gate_time_s"]+d["read_latch_s"]
    loss=d["constant_odd_loss_rate_upper_s"]
    dephase=d["constant_orbital_dephasing_rate_upper_s"]
    u=split["spurious_split_assignment_fraction_of_split_flags_max"]
    w=1-2*split["accepted_sector_reference_inclusive_trace_distance"]
    m0=4*(1-u)*w
    zero=4*u
    witness_deadline=math.log(m0/(2*math.sqrt(2)+zero))/(loss+dephase)-overhead
    tau_upper=min(split["hold_s"]-overhead,witness_deadline)
    vfloor=math.pi*D/(2*d["actual_speed_limit_m_s"])
    afloor=math.pi*math.sqrt(D/(2*d["actual_acceleration_limit_m_s2"]))
    def init_err(a):
        return eps*df*math.pi**2*(1+math.exp(-a))/(2*(a*a+math.pi**2))
    def fast_bound(t):
        a=lower*t
        # Young's L2 convolution inequality, no assumption of constant Gamma.
        return max(v*(1-v) for v in (p[0],p[-1]))*beta*df**2*math.pi**2/(8*a)+init_err(a)
    l,r=1.e-10,1.e-5
    for _ in range(55):
        mid=(l+r)/2
        if fast_bound(mid)>goal:l=mid
        else:r=mid
    thermfloor=r
    mass=d["mechanical_mass_kg"]
    omega=2*math.pi*d["mechanical_frequency_Hz"]
    damp=mass*omega/d["mechanical_Q"]
    A=d["illustrative_extra_motion_dephasing_A_s"]
    def mermin(t):
        return m0*math.exp(-(loss+dephase)*(t+overhead))-zero
    rows={}
    for tag in ("slow","fast"):
        t=d[tag+"_stroke_s"]
        init=init_err(lower*t)
        intervals={}
        for direction in (1,-1):
            # At equilibrium onset, larger Gamma follows the monotone target
            # more closely, at every instant, also bounding all rates in [lo,hi].
            freq=f if direction==1 else f[::-1]
            pe=p if direction==1 else p[::-1]
            named={g:per_stroke(freq,pe,math.exp(-g*t/N)) for g in (lower,gamma,upper)}
            wmin=min(a[0][0] for a in named.values())-init
            wmax=max(a[0][1] for a in named.values())+init
            pendlo=min(a[1][0] for a in named.values())-eps*math.exp(-lower*t)
            pendhi=max(a[1][1] for a in named.values())+eps*math.exp(-lower*t)
            dUlo=freq[-1]*pendlo-freq[0]*(pe[0]+eps)
            dUhi=freq[-1]*pendhi-freq[0]*(pe[0]-eps)
            base_work=direction*equilibrium
            assert wmin>base_work and wmax-base_work < fast_bound(t)*1.02
            intervals["forward" if direction==1 else "reverse"]={
                "mean_work_over_h_MHz":[wmin*1e-6,wmax*1e-6],
                "dissipative_excess_over_h_MHz":[(wmin-base_work)*1e-6,(wmax-base_work)*1e-6],
                "center_rate_quadrature_enclosure_MHz":[x*1e-6 for x in named[gamma][0]],
                "heat_to_marker_bath_over_h_MHz":[(wmin-dUhi)*1e-6,(wmax-dUlo)*1e-6]
            }
        ef=intervals["forward"]["dissipative_excess_over_h_MHz"]
        er=intervals["reverse"]["dissipative_excess_over_h_MHz"]
        integrated_speed_squared=D*D*math.pi**2/(8*t)
        damping_work=damp*integrated_speed_squared
        thermal_variance_Hz2=2*k*T*damping_work/h**2
        se=d["per_mean_statistical_target_Hz"]
        # Two directions; each error target divided between mechanical noise
        # and the bounded thermal-marker work. Total probability budget .01.
        normal=NormalDist().inv_cdf(1-.01/8)
        n_mech=math.ceil((normal*math.sqrt(thermal_variance_Hz2)/(se/2))**2)
        n_marker=math.ceil(df**2*math.log(8/.01)/(2*(se/2)**2))
        rows[tag]={
            "stroke_ns":t*1e9,"elapsed_with_analysis_ns":(t+overhead)*1e9,
            "work_by_direction":intervals,
            "hysteresis_forward_plus_reverse_over_h_MHz":[ef[0]+er[0],ef[1]+er[1]],
            "bidirectional_estimate_minus_equilibrium_over_h_MHz":[(ef[0]-er[1])/2,(ef[1]-er[0])/2],
            "uniform_analytic_one_way_excess_bound_MHz":fast_bound(t)*1e-6,
            "conditional_Gaussian_mechanical_single_stroke_sigma_over_h_GHz":math.sqrt(thermal_variance_Hz2)*1e-9,
            "mean_mechanical_damping_work_over_h_GHz":damping_work/h*1e-9,
            "maximum_speed_m_s":math.pi*D/(2*t),
            "maximum_acceleration_m_s2":math.pi**2*D/(2*t*t),
            "inertial_force_scale_pN":mass*math.pi**2*D/(2*t*t)*1e12,
            "required_relative_damping_error_for_1MHz":se*h/damping_work,
            "odd_survival_floor":math.exp(-loss*(t+overhead)),
            "Mermin_per_initial_split_flag_floor":mermin(t),
            "additional_motion_phase_noise_visibility":math.exp(-A/t),
            "design_independent_completed_strokes_per_direction_for_1MHz_at_99pct":max(n_mech,n_marker),
            "mechanical_and_marker_variance_SE1MHz_equivalent_trials":
                math.ceil((thermal_variance_Hz2+df**2/4)/se**2)
        }
    assert rows["slow"]["uniform_analytic_one_way_excess_bound_MHz"]<1.
    assert min(rows["fast"]["work_by_direction"][s]["dissipative_excess_over_h_MHz"][0]
               for s in ("forward","reverse"))>1.
    assert thermfloor < tau_upper and mermin(tau_upper)>2*math.sqrt(2)
    # Exact no-go for this specific coherence observable in the alternate
    # model, even with ideal flags and perfect gate calibrations.
    tbest=math.sqrt(A/(loss+dephase))
    alt=4*math.exp(-(loss+dephase)*(tbest+overhead)-A/tbest)
    assert alt < 2*math.sqrt(2)
    unprepared=max(abs(p0-1/(1+math.exp(beta*f0))) for p0 in (p[0],p[-1]))+.002
    waiting=math.log(unprepared/eps)/lower
    return {
        "endpoints_f_GHz":[f[0]*1e-9,f[-1]*1e-9],"Gibbs_excited_populations":[p[0],p[-1]],
        "quasistatic_marker_work_over_h_MHz":equilibrium*1e-6,
        "quasistatic_marker_force_aN":-h*equilibrium/D*1e18,
        "certified_sufficient_work_time_floor_ns":thermfloor*1e9,
        "mechanical_speed_and_acceleration_stroke_floors_ns":[vfloor*1e9,afloor*1e9],
        "Mermin_only_upper_stroke_ns":witness_deadline*1e9,
        "intersected_sufficient_stroke_window_ns":[max(thermfloor,vfloor,afloor)*1e9,tau_upper*1e9],
        "additional_preparation_wait_from_center_Gibbs_if_no_prepreset_ns":waiting*1e9,
        "stage_spring_N_m":mass*omega**2,
        "stage_thermal_position_rms_pm":math.sqrt(k*T/(mass*omega**2))*1e12,
        "free_amplitude_ringdown_ms":2*mass/damp*1e3,
        "ideal_readout_Mermin_peak_with_motion_dephasing_and_registered_odd_erasure":
            alt,
        "alt_optimal_stroke_ns":tbest*1e9,"work_and_witness":rows
    }


def tidy(x):
    if isinstance(x,dict): return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list): return [tidy(v) for v in x]
    return float(format(x,".11g")) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(calc(read("inputs.json")))
    if args.check:
        assert result == read("results.json")
        print("3776: detailed-balance scan, reversal lag, odd-sector lifetime and joint readout budget verified.")
    else:
        with (ROOT/"results.json").open("x",encoding="utf-8") as out:
            out.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
