"""Absolute optical force, a thermal holdout, and two causal electrode/support responses."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def linear_segment(state, tau, start, end, duration):
    """Exact endpoint and time integral of tau dx/dt + x = a + bt."""
    slope = (end-start)/duration
    decay = -np.expm1(-duration/tau)
    final = state+(start-state)*decay+slope*(duration-tau*decay)
    integral = duration*(start+end)/2-tau*(final-state)
    return final, integral/duration


def experiments(tau, settings, choice):
    x = np.full(len(tau), float(choice["initial_fraction"]))
    x, dark_before = linear_segment(x,tau,0,0,settings["dark_s"])
    data = []
    early_length = choice["mid_split_s"]
    late_length = settings["plateau_s"]-early_length
    for _ in range(settings["pulses_per_group"]):
        x,_ = linear_segment(x,tau,0,1,settings["ramp_s"])
        x,early = linear_segment(x,tau,1,1,early_length)
        x,late = linear_segment(x,tau,1,1,late_length)
        x,_ = linear_segment(x,tau,1,0,settings["ramp_s"])
        x,dark_after = linear_segment(x,tau,0,0,settings["dark_s"])
        plateau = (early_length*early+late_length*late)/settings["plateau_s"]
        data.append([plateau-(dark_before+dark_after)/2, late-early,dark_after-dark_before])
        dark_before = dark_after
    return np.array(data)


def evaluate():
    cfg = read(HERE/"inputs.json")
    obs, ctrl = cfg["measured"],cfg["candidate_dynamics"]
    c, h = (cfg["constants"][k] for k in ("c_m_s","h_J_s"))
    force_per_W = 2*obs["passes"]*math.cos(math.radians(obs["angle_deg"]))/c*1e6
    mech,heat = obs["mechanical_power_W"],obs["thermal_power_W"]
    mwidth,hwidth = obs["mechanical_expanded_width_W"],obs["thermal_expanded_width_W"]
    delta = mech-heat
    box = np.array([delta-mwidth-hwidth,delta+mwidth+hwidth])
    norm = abs(delta)/math.hypot(mwidth,hwidth)
    impulse = force_per_W*heat*obs["plateau_s"]
    photons_per_s = heat*(obs["wavelength_nm"]*1e-9)/(h*c)
    poisson_mean = photons_per_s*obs["plateau_s"]
    quantum_pressure_rms = force_per_W*heat/math.sqrt(poisson_mean)
    # A photon traverses every reflection in the lossless, fixed routing:
    # treating the fourteen hits as independent would divide this RMS by sqrt(14).
    # One ratio for two absolute power ports; the separate widths are
    # expanded uncertainties, not deterministic bounds or one sigma.
    ratios = [(mech-mwidth)/(heat+hwidth),(mech+mwidth)/(heat-hwidth)]
    tau = np.array(ctrl["tau_s"],float)
    data = experiments(tau,obs,ctrl)
    mean = data.mean(axis=0)
    ratio = mean[0,0]/mean[0,1]
    coeff = ctrl["fast_bias_microN_at_nominal_plateau"]*np.array([1,-ratio])
    differential = data@coeff
    assert abs(np.mean(differential[:,0]))<1e-12
    # Keeping the two independent observations (ABA and plateau evolution)
    # determines both support amplitudes under the registered two-time family.
    two = mean[:2]
    assert abs(np.linalg.det(two))>0.01
    fitted = np.linalg.solve(two,np.array([0,np.mean(differential[:,1])]))
    assert np.allclose(coeff,fitted)
    held = np.array([data[0,0]@coeff,data[-1,0]@coeff])
    # Independent trajectory check by integrating with an exponential midpoint
    # propagator on a finer grid and using trapezoids, including shared dark intervals.
    x = np.zeros_like(tau)
    def sampled(a,b,t):
        nonlocal x
        steps=int(t*50)
        dt=t/steps
        alpha=np.exp(-dt/tau)
        history=[x]
        for i in range(steps):
            x=alpha*x+(1-alpha)*(a+(b-a)*(i+0.5)/steps)
            history.append(x)
        return np.mean((np.array(history[1:])+np.array(history[:-1]))/2,axis=0)
    previous=sampled(0,0,obs["dark_s"])
    numerics=[]
    for _ in range(3):
        sampled(0,1,obs["ramp_s"])
        x1=sampled(1,1,ctrl["mid_split_s"])
        x2=sampled(1,1,obs["plateau_s"]-ctrl["mid_split_s"])
        sampled(1,0,obs["ramp_s"])
        following=sampled(0,0,obs["dark_s"])
        numerics.append([(x1+x2-previous-following)/2,x2-x1,following-previous])
        previous=following
    assert np.max(abs(np.array(numerics)-data[:3]))<3e-6
    return dict(force_microN_per_W=round(force_per_W,10),mechanical_force_microN=round(force_per_W*mech,6),
                thermal_prediction_microN=round(force_per_W*heat,6),
                residual_microN=round(force_per_W*delta,6),
                expanded_width_rectangle_residual_microN=np.round(box*force_per_W,6).tolist(),
                force_to_thermal_ratio_extremes=np.round(ratios,8).tolist(),
                normalized_difference_IF_independent_expanded_errors=round(norm,6),
                plateau_impulse_microN_s_from_exit_mean=round(impulse,4),
                conditional_Poisson_rms_force_per_pulse_N=float(format(quantum_pressure_rms*1e-6,'.9g')),
                mean_photons_per_s_equivalent_under_monochromatic_assumption=float(format(photons_per_s,".10g")),
                thermal_support_candidate=dict(mean_responses=np.round(mean,10).tolist(),
                    steady_coefficients_microN=np.round(coeff,8).tolist(),
                    mean_ABA_addition_microN=round(float(np.mean(differential[:,0])),10),
                    mean_late_minus_early_extra_microN=round(float(differential[:,1].mean()),7),
                    first_and_last_ABA_extra_microN=np.round(held,7).tolist(),
                    determinant_two_readouts=round(float(np.linalg.det(two)),8),
                    required_each_model_halfwidth_below_microN=round(abs(float(differential[:,1].mean()))/2,8),
                    example_halfwidth_pass=bool(abs(differential[:,1].mean())>2*cfg["test_width_microN_for_time_contrast"])),
                observed="Only the published means and expanded uncertainties form the numerical cross-standard holdout. No pulse-level covariance or ramp shape was inferred.")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    out=evaluate()
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert out==read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(out,ensure_ascii=False))
