"""Reciprocal observables at fixed-voltage nuclear gates and a calibrated RF port."""
import argparse
import json
from math import expm1, isclose, log, pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compute():
    inp = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    h = inp["h_Js"]
    hbar = h/(2*pi)
    e = inp["e_C"]
    z = inp["cold_line_example_ohm"]
    sdc, dsdc = [1000*v for v in inp["dc_quadrupole_Hz_per_mV"]]
    data = []
    for i, (m, step) in enumerate(zip(inp["transitions_upper_m"], inp["step"])):
        f = inp["nominal_frequency_MHz"][i] * 1e6
        omega = 2*pi*f
        polar = step * (m - step/2)
        amplitude, err = [1000*v for v in inp["rf_rabi_Hz_per_mV"][i]]
        charge = h*amplitude
        nth = 1/expm1(h*f/(inp["kB_J_K"]*inp["illustrative_mode_temperature_K"]))
        # Local, weak and reciprocal electric environment with Re Z specified at the electrode.
        emission = 2*omega*z*charge**2/hbar
        # Matched incoming travelling wave has half the open-end node voltage.
        ratio_per_incident_peak = 2*amplitude
        emission_by_flux = 2*pi**2*h*f*z*ratio_per_incident_peak**2
        assert isclose(emission, emission_by_flux, rel_tol=1e-12)
        couplings = []
        for load in inp["example_loads_ohm"]:
            vzpf = omega*sqrt(hbar*load/2)
            couplings.append({"Z_ohm":load,"V_zpf":vzpf, "single_quantum_g_over_2pi_Hz":amplitude*vzpf})
        data.append({"transition_size":step, "static_charge_excited_minus_ground_C":-h*sdc*polar,
                     "static_charge_excited_minus_ground_in_e":-h*sdc*polar/e,
                     "static_charge_width_C":h*dsdc*polar,"rf_charge_modulus_C":charge,
                     "rf_charge_width_C":h*err, "current_peak_A_at_nominal_f":omega*charge,
                     "cold_emission_per_s_50ohm_local":emission,
                     "time_for_half_decay_in_years_if_only_cold_port":log(2)/emission/(86400*365.25),
                     "n_thermal_at_design_T":nth, "thermal_up_per_s":nth*emission,
                     "thermal_down_per_s":(1+nth)*emission,
                     "single_mode_electrical_couplings":couplings,
                     "Z_to_reach_illustrative_reference_linewidth_ohm":
                         2/hbar*(inp["independent_linewidth_Hz"]/(amplitude*omega))**2,
                     "T_for_harmonic_vacuum_99pct_K":h*f/(inp["kB_J_K"]*log(100))})
    return {"calibrated_local_voltage_examples":data,
            "return_current_amplitude_ratio_at_registered_f":data[0]["current_peak_A_at_nominal_f"]/data[1]["current_peak_A_at_nominal_f"]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert isclose(a,b,rel_tol=1e-11,abs_tol=1e-45), (a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    r=compute()
    if ap.parse_args().check:
        compare(r,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3746 reciprocal charge, returning photon flux, thermal and voltage conventions verified")
    else:
        print(json.dumps(r,indent=2))
