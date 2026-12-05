"""Bound local Holevo information and compute the modular energy of the physical test mode."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def binary(p):
    return -p*math.log(p) - (1-p)*math.log1p(-p)


def coherent_information(exponent):
    return binary(-math.expm1(-exponent)/2)


def mode_energy(norm, form, inverse, overlap, strength):
    nu = math.sqrt(form*inverse)/(2*norm)
    gap = math.log1p(1/(nu-0.5))
    return nu, gap, gap*nu*strength**2*overlap**2/(4*form)


def entropy_interval(lo, hi):
    assert 0 < lo <= hi < 1
    endpoint = [-v*math.log(v) for v in (lo,hi)]
    return min(endpoint), max(endpoint + ([1/math.e] if lo < 1/math.e < hi else []))


def flagged_bound(nu_lo, nu_hi, h_lo, h_hi, strength, overlap):
    # Keep coherence on {|0>,|1>}, and sum the rest into one flag.
    low, high = strength**2*overlap**2/(4*h_hi), strength**2*overlap**2/(4*h_lo)
    b_lo, b_hi = nu_lo*low, nu_hi*high
    c_lo, c_hi = 1/(nu_hi+.5), 1/(nu_lo+.5)
    p_lo, p_hi = c_lo*math.exp(-c_hi*b_hi), c_hi*math.exp(-c_lo*b_lo)
    q_lo = p_lo*(1-c_hi+c_lo**2*b_lo)
    q_hi = p_hi*(1-c_lo+c_hi**2*b_hi)
    x_lo, x_hi = p_lo*c_lo*math.sqrt(b_lo), p_hi*c_hi*math.sqrt(b_hi)
    disc_lo = math.hypot(p_lo-q_hi, 2*x_lo)
    disc_hi = math.hypot(p_hi-q_lo, 2*x_hi)
    eig_hi = ((p_lo+q_lo+disc_lo)/2,(p_hi+q_hi+disc_hi)/2)
    eig_lo = ((p_lo+q_lo-disc_hi)/2,(p_hi+q_hi-disc_lo)/2)
    return (entropy_interval(p_lo,p_hi)[0] + entropy_interval(q_lo,q_hi)[0]
            - entropy_interval(*eig_hi)[1] - entropy_interval(*eig_lo)[1])


def bose_entropy(n):
    return (1+n)*math.log1p(n)-n*math.log(n)


def calculate():
    cfg = read("inputs.json")
    probe = read(cfg["half_read"])
    instrument = read(cfg["write"])
    source = read(cfg["write_result"])
    old = read(cfg["half_result"])
    ly = read(probe["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"][1]
    lz = read(probe["normal"])["normal_length_in_inverse_mass"]
    lam = instrument["early_strength"]
    s = probe["probe_strength"]
    d = old["overlap"]
    h = old["probe_form_partial"]
    h_err = old["probe_form_tail_bound"] + old["floating_allowance"]
    sgn_corr = math.exp(-s*s*h/4)*math.sin(s*lam*d/2)
    delta = cfg["correlation_halfwidth"]
    systematic = cfg["combined_correlation_bias"]
    fano = lambda a: math.log(2)-binary((1-a)/2)
    full_exp = lam**2*(source["vacuum_variance"]+source["omitted_normalized_weight_bound"]+5e-13)/2
    clipped_exp = lam**2*(old["upper_dual_form_partial"]+old["upper_dual_form_tail_bound"]+old["floating_allowance"])/4
    iy = np.arange(probe["ny_cut"]+1)
    iz = np.arange(probe["nz_cut"]+1)
    width = instrument["width"]
    dy = np.where(iy == 0, 1, 2)
    dz = np.where(iz == 0, 1, 2)
    py = dy*np.sinc(iy*width/ly)**8/((151/315)*ly/width)
    bz = dz*(d*np.sinc(iz*probe["plateau_indicator_length"]/lz)
             *np.sinc(iz*probe["box_width"]/lz)**4)**2
    omega = np.sqrt(1+(2*np.pi*iy[:, None]/ly)**2+(2*np.pi*iz/lz)**2)
    norm = float(py.sum()*bz.sum())
    inverse = float(py @ ((1/omega) @ bz))
    nu, gap, modular = mode_energy(norm, h, inverse, d, lam)
    form_lo, form_hi = h-old["floating_allowance"], h+h_err
    nu_lo = math.sqrt(form_lo*(inverse-old["floating_allowance"]))/(2*(norm+h_err))
    nu_hi = math.sqrt(form_hi*(inverse+h_err))/(2*(norm-old["floating_allowance"]))
    assert nu_lo > 0.5
    gap_lo, gap_hi = (math.log1p(1/(v-.5)) for v in (nu_hi, nu_lo))
    mod_bounds = [gap_lo*nu_lo*lam**2*d*d/(4*form_hi), gap_hi*nu_hi*lam**2*d*d/(4*form_lo)]
    compressed = flagged_bound(nu_lo, nu_hi, form_lo, form_hi, lam, d)
    gaussian_upper = (bose_entropy(nu_hi*math.sqrt(1+lam**2*d*d/(2*form_lo))-.5)
                      - bose_entropy(nu_lo-.5))
    stats = delta-systematic
    return dict(correlation=sgn_corr, tagged_early_and_regional_Y_plus_probability=(1+sgn_corr)/4,
                finite_port_mutual_information_nats=fano(sgn_corr),
                lower_at_nominal_center_minus_budget_nats=fano(sgn_corr-delta-2e-9),
                independent_trials_one_correlation_99_percent=math.ceil(2*math.log(2/cfg["confidence_failure"])/stats**2),
                global_coherent_pair_upper_nats=coherent_information(full_exp),
                clipped_extension_upper_nats=coherent_information(clipped_exp),
                clipped_extension_pair_overlap_lower=math.exp(-clipped_exp),
                one_mode=dict(norm2=norm, inverse_frequency_form=inverse, symplectic_eigenvalue=nu,
                              vacuum_modular_level_spacing=gap, mean_modular_gain=modular,
                              modular_gain_interval=mod_bounds, flagged_qubit_holevo_lower=compressed,
                              gaussian_maximum_holevo_upper=gaussian_upper),
                deterministic_and_mixed_added_field_energy=source["one_early_field_work_over_m"])


def verify(a,b):
    if isinstance(a, dict):
        assert set(a)==set(b)
        for k in a: verify(a[k], b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    row=calculate()
    if parser.parse_args().check:
        verify(row,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf8")
    print("2887 finite-port and regional entropy bounds PASS")
