"""Transport one measured linear contact into two-load quantum work statistics."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def load_round(name):
    spec=importlib.util.spec_from_file_location("previous_round_"+name,HERE.parent/name/"check.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calculate(P):
    d,vol,cal=[read(P[key]) for key in ("device","previous_voltage","impedance_calibration")]
    prev=read(P["previous_voltage_results"])
    vmod,mmod=load_round("3762"),load_round("3755")
    shells, static, _ = vmod.spectra(vol,d,0)
    delay=P["single_charge_delay_ps"]*1e-3
    dt=P["single_charge_actual_timestamp_halfwidth_ps"]*1e-3
    signed={f:row[3]-row[4] for f,row in shells.items() if f<=vol["cutoff_GHz"]}
    cosine=sum(m*math.cos(2*math.pi*f*delay) for f,m in signed.items())
    z=vol["isotropic_z"]
    zhi=cal["absolute_z_interval"][1]
    time_halfwidth=2*math.pi*dt*sum(f*abs(m) for f,m in signed.items())*zhi/z
    assert abs(cosine+static[3]-static[4]-prev["rows"][1]["single_charge_25ps_voltage_difference_equivalent_MHz"])<1e-7
    J=P["simulated_signed_single_charge_voltage_equivalent_MHz"]-cosine
    Jerr=time_halfwidth+P["equivalent_voltage_halfwidth_MHz"]+P["cosine_moment_model_and_calibration_halfwidth_MHz"]
    tau=P["work_Fourier_time_ns"]
    rad_MHz=2*math.pi*tau*1e-3
    eps=P["per_work_characteristic_complex_total_halfwidth"]
    k=P["possible_four_site_interaction_over_h_MHz"]
    # Use the worst calibrated oscillator amplitudes for bounds on the phase error.
    modes, _=mmod.spectrum(d,z,0)
    temperatures=[]
    for temp in d["temperatures_K"]:
        beta=d["Planck_Js"]*1e9/(d["Boltzmann_J_per_K"]*temp)
        wc=[u/math.tanh(beta*f/2) for f,u in modes]
        lam=sum(wc)
        log_mod=sum((math.cos(2*math.pi*tau*f)-1)*w for (f,_),w in zip(modes,wc))
        modulus=math.exp(log_mod)
        minimum_modulus=math.exp(log_mod*zhi/z)
        measured_phase_error=4*math.asin(eps/minimum_modulus)
        err=rad_MHz*Jerr+measured_phase_error
        phase_cases=[]
        for joint in (0,k):
            for s in (1,-1):
                centre=rad_MHz*(s*J+joint)
                phase_cases.append({"joint_contact_MHz":joint,"orientation":s,
                                    "centre_rad":centre,"observable_interval_rad":[centre-err,centre+err]})
        assert rad_MHz*k>2*err
        temperatures.append({"T_K":temp,"single_edge_work_characteristic_modulus":modulus,
            "minimum_modulus_from_z_calibration":minimum_modulus,
            "four_work_characteristic_product_modulus":modulus**4,
            "central_work_line_probability_model_lower_bound":math.exp(-lam*zhi/z),
            "four_spectrum_phase_halfwidth_rad":measured_phase_error,
            "phase_cases":phase_cases})
    sample=P["allocation_sampling_complex_halfwidth"]
    n_data=2*2*4
    N=math.ceil(4*math.log(4*n_data/P["family_failure_probability"])/sample**2)
    sumerror=(2*math.sin(rad_MHz*P["work_frequency_resolution_example_max_abs_error_MHz"]/2)
              +2*P["example_failed_full_work_transactions_fraction"]+sample)
    assert sumerror<=eps
    return {"neutral_cosine_correction_MHz":cosine,"time_uncertainty_MHz":time_halfwidth,
            "estimated_DeltaJ_MHz":J,"DeltaJ_halfwidth_MHz":Jerr,
            "baseline_bare_model_DeltaJ_MHz":static[3]-static[4],
            "inferred_linear_contact_MHz":J-static[3]+static[4],
            "added_four_charge_even_phase_rad":rad_MHz*k,"thermal_work_rows":temperatures,
            "number_distinct_work_exposures":n_data,"sufficient_independent_triggers_per_exposure":N,
            "total_triggers":N*n_data,"example_total_complex_halfwidth":sumerror}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    def rounded(v):
        if isinstance(v,float):
            return float(format(v,".10g"))
        if isinstance(v,list):
            return [rounded(a) for a in v]
        if isinstance(v,dict):
            return {k:rounded(a) for k,a in v.items()}
        return v
    val=rounded(calculate(read("inputs.json")))
    f=HERE/"results.json"
    if ap.parse_args().check:
        if val!=json.loads(f.read_text(encoding="utf8")):
            raise SystemExit("3763 differs")
        print("3763: held-out joint quantum work law, single-charge calibration and phase bounds verified")
    else:
        f.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
