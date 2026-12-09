"""Transfer a ratio of impulsive thermal work to a held-out geometric response."""
import json
import sys
from pathlib import Path
from math import isclose, pi, sin, sqrt

HERE = Path(__file__).resolve().parent


def measures(mass, low, high, ratio):
    k = mass*low**2/2
    h = mass*(high**2-low**2)/2
    compliance = (1/k+1/(k+h))/4
    stiffness = 1/(ratio*compliance)
    return compliance, stiffness, stiffness-h/2


def kernel(freq2, t):
    return 2*(sin(sqrt(freq2)*t/2)/sqrt(freq2))**2


def compute(params):
    past = json.loads((HERE/params["baseline"]).read_bytes())
    cal = past["calibration"]
    save = past["holdout"]
    m = past["node_mass_kg"]
    lo, hi = cal["rectangle_rad_s"], cal["breathing_rad_s"]
    e = cal["shared_frequency_halfwidth_rad_s"]
    acc, ea = cal["initial_width_accel_m_s2"], cal["accel_halfwidth_m_s2"]
    t, et = save["clock_s"], save["clock_halfwidth_s"]
    ratio, er = params["observed_work_ratio"],params["ratio_halfwidth"]
    chi, kd, kappa = measures(m,lo,hi,ratio)
    _,upper,_ = measures(m,lo+e,hi+e,ratio-er)
    _,lower,_ = measures(m,lo-e,hi-e,ratio+er)
    w2, wmin, wmax = (4*v/m for v in (kd,lower,upper))
    assert sqrt(wmax)*(t+et)<pi
    assert lower>m*((hi+e)**2-(lo-e)**2)/4
    linear = acc*kernel(w2,t)
    L = past["side_m"]
    kmin, kmax = m*(lo-e)**2/2, m*(lo+e)**2/2
    hmin = m*((hi-e)**2-(lo+e)**2)/2
    fmax = m*(acc+ea)/2
    side_bound = fmax/sqrt(kmin*hmin)
    nonlinear = (t+et)**2/2*(2*kmax/m)*side_bound/(L-side_bound)*3*fmax/hmin
    ruler = save["differential_ruler_halfwidth_m"]
    band = [(acc-ea)*kernel(wmax,t-et)-nonlinear-ruler,
            (acc+ea)*kernel(wmin,t+et)+nonlinear+ruler]
    assert band[0]>save["decision_threshold_m"]
    kBT = params["bath_temperature_K"]*params["boltzmann_J_per_K"]
    g = m*acc/(2*past["source"]["seat_travel_m"])
    h = m*(hi**2-lo**2)/2
    alt_kd = h/2+params["comparison_kappa_N_per_m"]
    temp_ratio = ratio*chi*alt_kd
    alt_pred = acc*kernel(4*alt_kd/m,t)
    wx = g*kBT*chi/2
    wd = g*kBT/(2*kd)
    assert abs(wd/wx-ratio)<1e-11 and abs(g*kBT*temp_ratio/(2*alt_kd)-wd)<1.e-32
    return dict(work_ratio=ratio, horizontal_compliance_m_per_N=chi,k_D_N_per_m=kd,
                estimated_extra_stiffness_N_per_m=kappa,omega_D_rad_s=sqrt(w2),
                linear_prediction_um=linear*1e6,physical_reading_interval_um=[v*1e6 for v in band],
                finite_pulse_geometry_error_bound_um=nonlinear*1e6,
                sqrt_mean_square_horizontal_pm=sqrt(kBT*chi)*1.e12,
                sqrt_mean_square_diagonal_pm=sqrt(kBT/kd)*1.e12,
                work_x_J=wx,work_d_J=wd,
                shots_per_port_for_one_asymptotic_standard_error=(2*ratio/er)**2,
                alternative_shear_to_width_temperature=temp_ratio,
                alternative_reading_um=alt_pred*1e6)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        assert isclose(actual, saved, rel_tol=2e-10, abs_tol=1e-34), (actual, saved)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / "results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
