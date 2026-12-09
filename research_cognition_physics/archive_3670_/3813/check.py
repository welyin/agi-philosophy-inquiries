"""Thermal donor spin transfer into the physical torsion port of the six-cell contact."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def calculate():
    cfg = read(HERE/"inputs.json")
    source_dir = (HERE/cfg["thermal_ledger"]).parent
    source = read(HERE/cfg["thermal_ledger"])
    old = read(HERE/cfg["prior_counts"])
    base = read(source_dir/source["base"])
    stage = read(HERE/cfg["original_stage"])
    sep = read(HERE/cfg["separator"])
    h = base["Planck_Js"]
    hb = h/(2*math.pi)
    kt = base["Boltzmann_J_per_K"]*stage["temperature_K"]
    f = read(source_dir/source["source"])["marker_gap_Hz"]
    q = 1/(1+math.exp(h*f/kt))
    qc = 1/(1+math.exp(h*f/(base["Boltzmann_J_per_K"]*source["cold_preparation_K"])))
    d = q-qc
    dt = source["slot_s"]
    count = source["number_slots"]
    a = -math.expm1(-stage["recovery_rate_s"]*dt)
    assert math.isclose(a*d*count*h*f/2, old["cases"][1]["right_mean_power_to_work_bit_W"]*count*dt,rel_tol=1e-8)
    radius = cfg["stage_radius_m"]
    I = stage["mechanical_mass_kg"]*radius**2
    om = 2*math.pi*stage["mechanical_frequency_Hz"]
    c = om/(2*stage["mechanical_Q"])
    wd = math.sqrt(om**2-c*c)
    strobe = math.pi/wd
    assert count % 2 == 0 and abs(count*dt-strobe)<1e-15
    width = cfg["contact_pulse_s"]/2+cfg["pulse_time_error_s"]
    assert 2*cfg["link_swap_s"]*cfg["transport_links_per_side"]+2*width<=dt
    assert strobe < sep["hold_s"]
    def kernel(t, port):
        # Dimensionless outputs are (I wd phi)/hbar and L/hbar.
        s,co = math.sin(wd*t),math.cos(wd*t)
        b = -c/wd if port=="momentum" else 0.
        u,v = (1.,b) if port=="momentum" else (0.,1.)
        value = u*co+v*s
        deriv = wd*(-u*s+v*co)-c*value
        return math.exp(-c*t)*value,math.exp(-c*t)*deriv
    schedule = {"separated":[1]*count,"mixed":[0]*count,
                "positive_then_negative":[1]*(count//2)+[-1]*(count//2),
                "negative_then_positive":[-1]*(count//2)+[1]*(count//2),
                "fixed_four_donors_separated":[(1-a/4)**j for j in range(count)]}
    # Calibration is from source occupations and/or direct energy ledger, independent of torsion.
    uncertainty_q = source["independent_incoming_occupation_halfwidth"]+source["common_occupation_halfwidth"]
    delta_slot = a*uncertainty_q+cfg["signed_contact_transfer_error_per_slot"]
    modes={}
    time_errors={}
    for name, signs in schedule.items():
        out = {}
        torque = a*d*sum(signs)
        for port in ("angle","momentum"):
            sample = [kernel(strobe-(j+.5)*dt,port) for j in range(count)]
            nominal = a*d*sum(s*k[0] for s,k in zip(signs,sample))
            amplitude = math.hypot(1,c/wd) if port=="momentum" else 1.
            second = amplitude*(wd**2+c**2)
            # Taylor bounds the kernel change anywhere during a pulse, even if the current changes sign.
            shape = a*cfg["bulk_pulse_area_max_rad"]*sum(abs(kp)*width+second*width**2/2 for _,kp in sample)
            energy = delta_slot*sum(abs(k) for k,_ in sample)
            err = shape+energy
            out[port]={"nominal_hbar":nominal,"finite_gate_and_source_interval_hbar":[nominal-err,nominal+err],
                       "rim_displacement_m_if_angle":nominal*hb*radius/(I*wd) if port=="angle" else None}
            time_errors[port]={"timing_and_shape_hbar":shape,"energy_input_hbar":energy}
        out["total_source_angular_impulse_hbar"]=torque
        out["integrated_right_bare_energy_J"]=torque*h*f/2
        out["integrated_left_bare_energy_J"]=-torque*h*f/2
        out["angular_impulse_received_by_spring_and_damping_hbar_mean_nominal"]=torque-out["momentum"]["nominal_hbar"]
        modes[name]=out
    nmin=modes["negative_then_positive"]["momentum"]["finite_gate_and_source_interval_hbar"][0]
    reuse_energy=read(HERE/cfg["reuse_counts"])["energy_J"]["right_net_20slots_reuse"]
    assert math.isclose(modes["fixed_four_donors_separated"]["integrated_right_bare_energy_J"],reuse_energy,rel_tol=1e-10)
    nmax=modes["positive_then_negative"]["momentum"]["finite_gate_and_source_interval_hbar"][1]
    assert nmin>0 and nmax<0
    assert abs(modes["separated"]["momentum"]["nominal_hbar"])<1e-5
    sigma_l=math.sqrt(I*kt)/hb
    sig_b=sigma_l*math.sqrt(-math.expm1(-2*c*strobe))
    residual=min(nmin,-nmax)-cfg["mechanical_systematic_budget_hbar"]
    assert residual>0
    # Mechanical noise and both readheads may be correlated. Triangle is conservative.
    max_current=count*cfg["bulk_pulse_area_max_rad"]*math.hypot(1,c/wd)
    sig_read=cfg["each_meter_rms_hbar"]*(1+math.exp(-c*strobe))
    sig_total=sig_b+max_current+sig_read
    shots=math.ceil(sig_total**2/(cfg["probability_error_target"]*residual**2))
    return {"source":{"gap_Hz":f,"marker_q":q,"per_slot_mean_directed_impulse_hbar":a*d,
                      "one_step_right_energy_J":a*d*h*f/2,"signed_calibration_halfwidth_per_slot":delta_slot,
                      "original_partner_odd_hold_ns":1e9*sep["hold_s"]},
            "shaft":{"inertia_kg_m2":I,"half_period_ns":strobe*1e9,"angle_quantum_in_rim_m":hb*radius/(I*wd),
                     "free_spin_recoil_over_h_Hz":hb**2/(2*I*h),"thermal_rotational_doppler_rms_Hz":math.sqrt(kt/I)/(2*math.pi),
                     "rms_thermal_angle_rad":math.sqrt(kt/(I*om**2)),"rms_thermal_L_hbar":sigma_l,
                     "rms_strob_bath_hbar":sig_b,"total_rms_bound_hbar":sig_total,"per_arm_sufficient_5pct_sign_trials":shots,
                     "independent_runs_combined_sign_differential_margin_hbar":residual,
                     "link_distance_per_side_nm":1e9*cfg["transport_links_per_side"]*cfg["link_pitch_m"],
                     "time_to_return_ns":1e9*(2*cfg["link_swap_s"]*cfg["transport_links_per_side"]+cfg["contact_pulse_s"]),
                     "square_contact_exchange_over_2pi_GHz":1/(4*cfg["contact_pulse_s"]*1e9),
                     "square_link_exchange_over_2pi_GHz":1/(4*cfg["link_swap_s"]*1e9)},
            "error_terms":time_errors,"schedules":modes}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if x is None:
        return y is None
    return math.isclose(x,y,abs_tol=1e-40,rel_tol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=calculate()
    if args.check:
        assert close(data,read(HERE/"results.json"))
        print("3813 timed axial-energy ledger and mechanical torque holdout reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
