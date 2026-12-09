"""Warm receiver channel with a local Kerr contact, finite sector and moment bounds."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    c = read(HERE/"inputs.json")
    d = read(HERE/c["device"])
    gate = read(HERE/c["cargo"])
    edge = read(HERE/c["edge"])
    h = d["Planck_Js"]
    kb = d["Boltzmann_J_per_K"]
    f = d["f0_Hz"]*math.sqrt(8*(1+4*d["lambda"]))
    k = 1/gate["common_population_lifetime_s"]
    eta = gate["relative_phase_visibility"]
    t_swap,t_in,t_contact,t_ret = c["pulse_durations_s"]
    assert math.isclose(t_swap,1/(4*edge["link_frequency_Hz"]))
    total = t_swap+t_in+t_contact+t_ret
    p = math.exp(-k*total)
    pre = math.exp(-k*(t_swap+t_in))
    force_window = gate["force_gate_after_swap_s"]
    pbar = p*(-math.expm1(-k*force_window))/(k*force_window)
    per_quantum = h*f*1e18/(4*d["length_unit_m"])
    cutoff = max(c["calibrated_receiver_numbers"])
    eps = c["normalized_choi_trace_distance_upper_on_each_sector"]
    nodes, weights = np.polynomial.legendre.leggauss(40)
    t = (nodes+1)*t_contact/2
    rows=[]
    for T in d["temperatures_K"]:
        z = math.exp(-h*f/(kb*T))
        nu = z/(1-z)
        tail = z**(cutoff+1)
        moment = tail*(cutoff+2+nu)
        dist = 2*eps*(1-tail)+tail
        mean_error = 2*eps*(1+nu-moment)+moment
        models=[]
        for angle in c["kerr_phase_candidates_rad"]:
            chi = angle/t_contact
            h1 = (k+1j*chi*cmath.exp(-(k+1j*chi)*t_contact))/(k+1j*chi)
            integral = np.dot(weights,k*np.exp(-(k+1j*chi)*t))*t_contact/2
            np.testing.assert_allclose(h1, integral+cmath.exp(-(k+1j*chi)*t_contact),atol=3e-15)
            one = 1-pre+pre*h1
            coherence = (1-z)/(1-z*one)
            finite_sum = sum((1-z)*z**n*one**n for n in range(40))
            assert abs(coherence-finite_sum)<2e-14
            # The switch-on interaction energy is hbar*chi times the occupation product.
            on = h*chi/(2*math.pi)*pre**2*nu/2
            net = on*(-math.expm1(-2*k*t_contact))
            W = p*eta*coherence.real
            models.append({"chi_angle_rad":angle, "thermal_complex_multiplier":[coherence.real,coherence.imag],
                           "W_hot_or_cold":W,"entangled_input_state_overlap":(p+W)/2,
                           "conditional_W_n0_to_n3":[p*eta*(one**n).real for n in range(cutoff+1)],
                           "nonlinear_switch_on_work_J":on,"net_nonlinear_switch_work_J":net})
        rows.append({"temperature_K":T,"Gibbs_ratio":z, "thermal_n":nu,
                     "tail_probability":tail,"tail_unconditional_number_bound":moment,
                     "unknown_partner_trace_distance_to_model_max":dist,
                     "linear_overlap_lower_after_finite_certification":p*(1+eta)/2-dist,
                     "positive_count_mean_error_with_passivity":mean_error,
                     "threshold_model_W_difference":models[0]["W_hot_or_cold"]-models[1]["W_hot_or_cold"],
                     "models":models})
    assert rows[-1]["threshold_model_W_difference"] > 2*gate["visibility_read_halfwidth"]
    return {"full_operation_duration_s":total,"final_occupation_survival":p,"force_window_survival":pbar,
            "delivered_single_excitation_excess_energy_J":p*h*f,
            "additional_force_per_r4_aN":-per_quantum*pbar,
            "max_calibration_output_fock_dimension":math.comb(3+cutoff+1,3),
            "rows":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=0,rtol=2e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    values=calculate()
    if args.check:
        compare(values,read(HERE/"results.json"))
        print("3701 warm phase, finite-sector channel, energy tail and force verified")
    else:
        print(json.dumps(values,indent=2))
