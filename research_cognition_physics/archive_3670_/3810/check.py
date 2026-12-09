"""Signed mechanical response of the same six-cell odd-charge thermal contact."""
import argparse
import cmath
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"))


def kernel_integral(lo, hi, c, wd, rate=0., offset=0.):
    """Integral of G'(u) exp(rate*u+offset) over an interval."""
    z = complex(rate-c, wd)
    return ((1+1j*c/wd)*(cmath.exp(z*hi+offset)-cmath.exp(z*lo+offset))/z).real


def advance(interval, target, rates, dt):
    ds = [math.exp(-rate*dt) for rate in rates]
    lower = min(d*interval[0]+(1-d)*target[0] for d in ds)
    upper = max(d*interval[1]+(1-d)*target[1] for d in ds)
    return lower, upper


def run(cfg):
    net = read(cfg["network"])
    ctl = read(cfg["mechanics"])
    odd = read(cfg["split"])
    contact = read(cfg["contact"])
    f0 = read(cfg["marker"])["marker_gap_Hz"]
    h = net["Planck_Js"]
    kT = net["Boltzmann_J_per_K"]*ctl["temperature_K"]
    force = h*contact["hidden_marker_gap_shift_per_strain_Hz"]/net["length_unit_m"]
    mass = ctl["mechanical_mass_kg"]
    om = 2*math.pi*ctl["mechanical_frequency_Hz"]
    k = mass*om**2
    c = om/(2*ctl["mechanical_Q"])
    wd = math.sqrt(om**2-c**2)
    T = math.pi/wd
    a = math.exp(-c*T)
    gamma = ctl["recovery_rate_s"]
    gl, gh = ctl["recovery_rate_uniform_lower_s"], ctl["recovery_rate_uniform_upper_s"]
    def occ(x):
        return 1/(1+math.exp((h*f0+force*x)/kT))
    p = occ(-force/(2*k))
    v = p*(1-p)
    L = force/(4*kT)
    sx = math.sqrt(kT/k+v*(force/k)**2)
    en = L*sx*math.sqrt(v)
    terminal_convolution = kernel_integral(0,T,c,wd,gamma,-gamma*T)
    opposite_convolution = kernel_integral(0,T,c,wd,-gamma)
    zero = math.atan2(wd,c)/wd
    bounds = ((0.,zero),(zero,T))
    duration_weight = sum(abs(kernel_integral(x,y,c,wd)-kernel_integral(x,y,c,wd,gamma,-gamma*T)) for x,y in bounds)
    impulse_weight = sum(abs(kernel_integral(x,y,c,wd)) for x,y in bounds)
    passive = -force*v*terminal_convolution
    center_variance = occ(0)*(1-occ(0))
    forward = -force*center_variance*(terminal_convolution-opposite_convolution)
    variable_err = en + max(gamma-gl,gh-gamma)*v/gamma
    response = {}
    for name, err in [("constant_rate", en), ("arbitrary_reversible_rate_in_band", variable_err)]:
        width = force*err*duration_weight
        response[name] = {"terminal_tag_covariance":[passive-width,passive+width],
                          "initial_tag_covariance":[passive-width,passive+width],
                          "stroboscopic_tag_covariance":[(1+a)*(passive-width),(1+a)*(passive+width)]}
    sig_free = math.sqrt(mass*kT*(-math.expm1(-2*c*T)))
    rms = sig_free+force*impulse_weight
    # Couple the unshifted thermal oscillator to the Gibbs mixture, conditional on tagged n(0).
    # Stop at the first different refresh outcome. At half-period the homogeneous p difference vanishes.
    mismatch = gamma*T*L*(1+c/wd)*force/k
    prep_error = rms*math.sqrt(mismatch)+force*impulse_weight*mismatch
    strob_low = response["constant_rate"]["stroboscopic_tag_covariance"][0]-prep_error
    strob_high = response["constant_rate"]["stroboscopic_tag_covariance"][1]+prep_error
    assert strob_low>0
    model = {"half_period_ns":1e9*T,"work_level_force_difference_aN":-1e18*force,
             "stationary_excited_fraction":p,"force_shift_of_trap_center_fm":1e15*force/k,
             "spectroscopic_negative_energy_shift_Hz":-force**2/(2*k*h),
             "passive_stationary":response,
             "forward_only_initial":0.,"forward_only_terminal":forward,
             "forward_only_stroboscopic":forward,
             "single_p_thermal_sigma":math.sqrt(mass*kT),
             "strob_mechanical_bath_sigma":sig_free,"strob_total_rms_upper":rms,
             "initial_product_first_mismatch_bound":mismatch,
             "initial_product_strob_deviation_bound":prep_error,
             "initial_product_constant_rate_strob_interval":[strob_low,strob_high],
             "ideal_single_port_stationary_trials_for_sign_95pct_chebyshev":
                 math.ceil(mass*kT/(.05*response["constant_rate"]["terminal_tag_covariance"][0]**2)),
             "ideal_strob_stationary_trials_for_sign_95pct_chebyshev":
                 math.ceil(rms**2/(.05*response["constant_rate"]["stroboscopic_tag_covariance"][0]**2)),
             "stage_thermal_position_rms_pm":1e12*math.sqrt(kT/k),
             "mean_abs_heat_tag_error_over_h_Hz_stationary":gh*T*force*math.sqrt(kT/k+(force/k)**2*p)/h}
    amp, ramp = cfg["displacement_m"],cfg["ramp_s"]
    assert math.isclose(force*amp/h, cfg["frequency_window_Hz"], rel_tol=1e-13)
    return_time = (math.pi/2+math.atan(c/wd))/wd
    read_overhead = read(cfg["gate"])["gate_time_s"]+ctl["read_latch_s"]
    maxloc = cfg["trajectory_mean_error_m"]
    def sample(sign, wait, steps):
        eps=ctl["endpoint_ready_probability_halfwidth"]
        interval=(occ(0)-eps,occ(0)+eps)
        for segment, duration in [("drive",ramp),("free",wait)]:
            def path(s):
                if segment=="drive":
                    return sign*amp*(1-math.cos(math.pi*s/ramp))/2
                return sign*amp*math.exp(-c*s)*(math.cos(wd*s)+c/wd*math.sin(wd*s))
            for i in range(steps):
                x0=path(duration*i/steps)
                x1=path(duration*(i+1)/steps)
                target=(max(0.,min(occ(x0),occ(x1))-L*maxloc),
                        min(1.,max(occ(x0),occ(x1))+L*maxloc))
                interval=advance(interval,target,(gl,gh),duration/steps)
        return interval
    rows={}
    for name,wait in [("eighth",math.pi/(4*wd)),("same_position",return_time)]:
        positive=sample(1,wait,cfg["substeps"])
        negative=sample(-1,wait,cfg["substeps"])
        gap=[negative[0]-positive[1],negative[1]-positive[0]]
        assert gap[0]>0
        margin=gap[0]/2-cfg["additional_signed_probability_error"]
        n=math.ceil(math.log(2/cfg["family_error"])/margin**2)
        elapsed=ramp+wait+read_overhead
        e=odd["spurious_split_assignment_fraction_of_split_flags_max"]
        vis=1-2*odd["accepted_sector_reference_inclusive_trace_distance"]
        mermin=4*(1-e)*vis*math.exp(-(ctl["constant_odd_loss_rate_upper_s"]+
                                    ctl["constant_orbital_dephasing_rate_upper_s"])*elapsed)-4*e
        rows[name]={"free_delay_ns":wait*1e9,"total_through_partner_analysis_ns":elapsed*1e9,
                    "plus_occupancy":positive,"minus_occupancy":negative,"minus_subtract_plus":gap,
                    "sign_counts_sufficient_per_arm":n,"conditional_partner_Mermin_floor":mermin,
                    "true_odd_survival_floor":math.exp(-ctl["constant_odd_loss_rate_upper_s"]*elapsed)}
        if name=="same_position":
            rows[name]["central_bare_energy_difference_over_h_MHz"]=[f0*x/1e6 for x in gap]
            guard = 2*force*maxloc/h
            rows[name]["loaded_level_energy_difference_over_h_MHz"]=[(f0*gap[0]-guard)/1e6,
                                                                    (f0*gap[1]+guard)/1e6]
    assert rows["same_position"]["total_through_partner_analysis_ns"] < odd["hold_s"]*1e9
    assert math.pi*amp/(2*ramp)<ctl["actual_speed_limit_m_s"]
    assert max(math.pi**2*amp/(2*ramp**2),om**2*amp)<ctl["actual_acceleration_limit_m_s2"]
    p_split=read(cfg["split_results"])["one_way_probability_with_registered_errors"][0]
    return {"central_gap_GHz":f0*1e-9,"same_event":model,
            "private_displacement_holdout":rows,
            "new_resources":{"peak_stored_elastic_J":k*amp**2/2,"peak_stored_elastic_over_h_Hz":k*amp**2/(2*h),
                "peak_static_restoring_force_pN":k*amp*1e12,"ramp_vmax_m_s":math.pi*amp/(2*ramp),
                "ramp_amax_m_s2":math.pi**2*amp/(2*ramp**2),"free_initial_amax_m_s2":om**2*amp,
                "mean_location_trace_tolerance_pm":maxloc*1e12,"marker_force_free_position_bound_pm":
                    force*return_time/(mass*wd)*1e12,"calibrated_t0_central_probability":occ(0),
                "both_arms_triggers_expected_using_min_split_before_herald_and_reset_losses":
                    2*rows["same_position"]["sign_counts_sufficient_per_arm"]/p_split}}


def matches(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(matches(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(matches(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=5e-9,abs_tol=1e-45)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(read("inputs.json"))
    if args.check:
        assert matches(result,read("results.json"))
        print("3810 joint marker energy and reciprocal stage holdout reproduced")
    else:
        (ROOT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
