"""Occupation time, finite-window mechanical response, and net pump-energy bounds."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def shear_frequency(mass, lo, hi, ratio):
    chi = (lo**-2 + hi**-2)/(2*mass)
    return math.sqrt(4/(mass*ratio*chi))


def decay_response(accel, omega, stop, lifetime):
    rate = 1/lifetime
    angle = omega*stop
    return accel*(math.exp(-rate*stop)-math.cos(angle)+rate/omega*math.sin(angle))/(rate**2+omega**2)


def calculate():
    cfg = read(HERE/"inputs.json")
    source_path = HERE/cfg["insert"]
    source = read(source_path)
    frame, bath = (read(source_path.parent/source[key]) for key in ("frame","thermal"))
    spec, cal, hold = source["spectrum"],frame["calibration"],frame["holdout"]
    n = spec["excited_count"]
    mass = frame["node_mass_kg"]
    t = hold["clock_s"]
    f = -n*spec["gap_difference_high_minus_low_J"]/spec["calibration_span_m"]
    fmax = f+n*spec["absolute_halfwidth_difference_J"]/spec["calibration_span_m"]
    el, eh = cal["rectangle_rad_s"],cal["breathing_rad_s"]
    fw = cal["shared_frequency_halfwidth_rad_s"]
    r, er = bath["observed_work_ratio"],bath["ratio_halfwidth"]
    omega = shear_frequency(mass, el, eh, r)
    wmin = shear_frequency(mass, el-fw, eh-fw, r+er)
    wmax = shear_frequency(mass, el+fw, eh+fw, r-er)
    assert wmax*(t+hold["clock_halfwidth_s"]) < math.pi
    hmin = mass*((eh-fw)**2-(el+fw)**2)/2
    e = cfg["h_J_s"]*cfg["c_m_s"]/(cfg["line_nm"]*1e-9)
    full = n*e
    floor = n*cfg["gap_lower_fraction"]*e
    budget = cfg["one_shot_net_budget_J"]
    recovery = cfg["luminescence_net_recovery"]
    tau = cfg["representative_lifetime_s"]
    assert budget <= source["energy"]["energy_store_J"] and recovery == 0
    area = tau*budget/((1-recovery)*floor)
    errs = hold["differential_ruler_halfwidth_m"]+source["fixture"]["unmodelled_hardware_allowance_um"]*1e-6
    cutoff = hold["decision_threshold_m"]-errs
    speed = 2*fmax/math.sqrt(mass*hmin)
    nonlinear_limit = speed*area
    required_area = cutoff/speed
    harmonic_speed = 2*fmax/(mass*wmin)
    harmonic_limit = harmonic_speed*area
    # Rearrange an occupation fraction <=1 at the maximum of the sine kernel.
    # At fixed L the upper envelope decreases with omega throughout this lobe.
    harmonic_required = 2/wmin*math.asin(cutoff*wmin/(2*harmonic_speed))
    alo, ahi = 0.1, 100.
    for _ in range(100):
        trial = (alo+ahi)/2
        if decay_response(2*f/mass, omega, t, trial) < hold["decision_threshold_m"]:
            alo = trial
        else:
            ahi = trial
    central_tau = (alo+ahi)/2
    assert math.isclose(decay_response(2*f/mass,omega,t,central_tau),hold["decision_threshold_m"])
    assert nonlinear_limit < errs and harmonic_limit < nonlinear_limit
    assert required_area < harmonic_required < t
    # Conditional mean uses pointwise occupation expectations. A pathwise
    # nonlinear upper bound plus Markov is valid even under adaptive pumping.
    return dict(
        excitation_energy_J=e, photon_energy_eV=e/1.602176634e-19,
        full_preparation_J=full, lower_energy_per_full_occupancy_J=floor,
        max_expected_occupied_time_s=area,
        no_repump_mean_D_at_stop_m=decay_response(2*f/mass,omega,t,tau),
        no_repump_other_center_mean_D_at_stop_m=decay_response(2*f/mass,omega,t,cfg["different_emitter_check_s"]),
        fixed_population_mean_D_at_stop_m=(2*f/mass)*(1-math.cos(omega*t))/omega**2,
        harmonic_any_schedule_mean_upper_m=harmonic_limit,
        exact_central_forces_any_schedule_mean_absolute_upper_m=nonlinear_limit,
        occupied_branch_early_release_probability_upper=nonlinear_limit/cutoff,
        necessary_area_full_mechanics_for_mean_at_threshold_s=required_area,
        necessary_lifetime_full_mechanics_budget_s=required_area*floor/budget,
        necessary_recovery_full_mechanics_at_5ns=1-budget*tau/(required_area*floor),
        necessary_net_energy_without_recycling_full_mechanics_J=required_area*floor/tau,
        necessary_area_harmonic_capped_s=harmonic_required,
        necessary_lifetime_harmonic_capped_s=harmonic_required*floor/budget,
        necessary_recovery_harmonic_capped_at_5ns=1-budget*tau/(harmonic_required*floor),
        necessary_net_energy_without_recycling_harmonic_capped_J=harmonic_required*floor/tau,
        uncontrolled_central_no_repump_lifetime_for_60um_s=central_tau,
        ideal_full_repopulation_power_W=full/tau,
        ideal_full_repopulation_energy_for_window_J=full*(1+t/tau))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    path=HERE/"results.json"
    if parser.parse_args().check:
        stored=read(path)
        assert stored.keys()==data.keys()
        for k,v in data.items():
            assert math.isclose(v,stored[k],rel_tol=2e-12,abs_tol=0), (k,v,stored[k])
        print("3673 occupation and energy checks passed")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
