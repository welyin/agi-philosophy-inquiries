"""Late, distributed optical parity in the fully loaded homogeneous model."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text("utf8"))


def calculate():
    cfg = read("inputs.json")
    box = read(cfg["local_read"])["narrow"]
    port = box["regional_flat_pulse"]
    spec = read(cfg["source"])["histories"]["narrow"]["menus"]
    replica = read(cfg["old_replica"])
    kappa = read(cfg["gravity"])["dimensionless_einstein_coupling"]
    k = read(cfg["wave"])["dimensionless_lattice_wavenumber"]
    T = read(cfg["durations"])["T_in_inverse_mass"]
    delta = read(cfg["read_calibration"])["regional_ramsey_window_over_inverse_mass"]
    h = cfg["hubble_cap"]
    V = box["volume"]
    a = (V / math.prod(box["grid"]))**(1 / 3)
    wmax = math.sqrt(12) / a
    latest = T * 1.001 + delta
    A = h * latest
    density_em = box["maxwell_vacuum_density"] + 2*k/V
    bank = replica["initial_bank_per_site_over_m"] + cfg["extra_work_per_site"]
    rho = (bank + cfg["extra_rest_per_site"])/a**3 + density_em
    rmax = rho * math.exp(6*A)
    hbound = math.sqrt(kappa*rho/3) + (3*kappa*rmax + 3*h*h)*latest
    assert hbound < h
    dg = kappa*rmax*math.exp(3*A)*latest**2
    em_p = box["extra_vacuum_dp_xy"]
    em_delta = (abs(em_p)*math.expm1(4*A)
                + 4*density_em*math.exp(4*A)*math.expm1(8*dg))
    # Terminal impulse/drive load. The ramsey controls are off during history.
    unsmeared_bound = port["variance_with_finite_window"] / (
        math.sin(wmax*delta/2)/(wmax*delta/2))**2
    branch_displacement = port["optimal_lambda"] * math.sqrt(unsmeared_bound)*math.exp(2*dg)
    max_single_f = math.sqrt(box["single_port_vacuum_variance"])*math.exp(2*dg)
    work_at_edge = 2*port["max_abs_local_pulse_area"]/delta*max_single_f*branch_displacement
    assert work_at_edge < cfg["extra_work_per_site"]
    # Bound errors in the Weyl vector, pointwise per +/- pair. Sinc drift from
    # isotropic expansion is real; only squeeze and phase curvature rotate it.
    rot = math.expm1(3*dg) + wmax*h*math.exp(A)*delta**2
    sinc_drift = wmax**2*delta**2*math.expm1(2*A)/24
    sinc_min = math.sin(wmax*delta/2)/(wmax*delta/2)
    phase_drive = (2*port["ramsey_field_work"] * math.exp(A)*delta/(6*sinc_min**2)
                   + 0.5*port["optimal_lambda"]**2*unsmeared_bound*math.expm1(6*dg))
    assert phase_drive < math.pi/2
    vfrac = (1+(sinc_drift+rot)/sinc_min)**2-1
    # For the four used legs the smallest amplitude exceeds 1/4 of the pair norm
    # up to a factor 2 (use 8 throughout). Real sinc drift changes amplitude only.
    qphase = k*h*math.exp(A)*delta**2
    code_complex = (1+8*(math.expm1(3*dg)+qphase)/sinc_min)**4-1
    code_real = (1+sinc_drift/sinc_min)**4-1
    gain_frac = (1+code_real)*math.exp(2*vfrac)-1
    gain = port["imaginary_axis_coherence_response"]
    source_ranges = {}
    windows = {}
    for menu, vals in spec.items():
        ds = vals["d0"]
        d = ds + em_p
        C = (abs(d)*math.expm1(4*A) + math.exp(4*A)*(
            em_delta + 2*vals["y_norm"]*math.exp(10*A)*dg))
        L = vals["asym_norm"] * 10*h*math.exp(14*A)
        park = replica["pointer_time_tau"]+replica["recouple_time_tau"]
        rem = (0.5*math.exp(8*A)*(1+4*A)*vals["osc_norm_over_w"]
               + math.exp(4*A)*abs(ds)*park)
        # Estimate at times that bracket the centre and the tiny pulse window.
        times = [T*0.999-delta, latest]
        assert ((abs(d)-C)*times[0]**2-L*latest**3/3-2*rem*latest)>0
        bounds = []
        for t in times:
            center = -k*kappa*d*t**3/3
            error = k*kappa*(C*t**3/3 + L*t**4/12 + rem*t**2)
            # Any departure of the pulse-time source from free propagation acts
            # only for the last delta. Allow the entire signed energy twice.
            error += 4*k*kappa*rmax*math.exp(5*A)*delta**3
            bounds.append((center-error, center+error))
        lo = min(x[0] for x in bounds)
        hi = max(x[1] for x in bounds)
        assert 0 < lo < hi < 1
        err = gain*(code_complex*(1+gain_frac)+gain_frac*math.sin(hi))
        source_ranges[menu] = [lo, hi]
        windows[menu] = [(gain*math.sin(lo)-err)*math.cos(phase_drive), gain*math.sin(hi)+err]
    gap = windows["record"][0]-windows["idle"][1]
    margin = gap-2*cfg["terminal_parity_bias_per_setting"]
    assert margin > 0
    return {"initial_density":rho, "hubble_upper":hbound, "shear_integral_upper":dg,
            "vacuum_pressure_drift_upper":em_delta,
            "ramsey_work_bank_edge_per_site_upper":work_at_edge,
            "allmode_variance_relative_error_upper":vfrac,
            "gain_fraction_upper":gain_frac, "code_phase_error_fraction_upper":code_complex,
            "uncompensated_pulse_phase_upper":phase_drive,
            "optical_phases":source_ranges, "signed_ramsey_means":windows,
            "separation_before_terminal_error":gap, "after_declared_error":margin,
            "sufficient_reps_per_switch":math.ceil(
                8*math.log(4/cfg["sampling_failure_cap"])/margin**2)}


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-20)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert close(result,read("results.json"))
        print("2873 complete Maxwell gravity-source and signed parity verified")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
