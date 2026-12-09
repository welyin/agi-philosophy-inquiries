"""All-trigger entanglement witness after a two-rail, gauge-coupled charge pulse."""

import argparse
import cmath
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def previous():
    spec = importlib.util.spec_from_file_location("charge_bridge_3755",ROOT / "../3755/check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rectangular(spectrum, beta, detuning, time_ns, z_relative_error):
    # All frequencies in GHz, time in ns. Origin island occupied with certainty.
    v = [(f,u,u/math.tanh(beta*f/2)) for f,u in spectrum]
    a = 2*math.pi*time_ns
    mean = detuning + sum(f*u for f,u,_ in v)
    second = mean**2 + sum(f*f*uc for f,u,uc in v)
    def integrand(s):
        phase = a*s
        logabs = sum((math.cos(phase*f)-1)*uc for f,_,uc in v)
        angle = phase*detuning + sum(math.sin(phase*f)*u for f,u,_ in v)
        return 2*(1-s)*(cmath.exp(complex(logabs, angle))).real
    count = 1024
    value = (1+sum(integrand(j/count) for j in range(1,count)))/count
    # phi'' bounded by a² M2; phi' bounded by a sqrt(M2).
    trapezoid = (4*a*math.sqrt(second)+2*a*a*second)/(12*count**2)
    shell_error = z_relative_error*math.hypot(2*sum(uc for _,_,uc in v),sum(u for _,u,_ in v))
    return value, trapezoid + shell_error


def calc(d):
    bridge = previous()
    network, m, old = [read(d[name]) for name in ("network","mobile","interference")]
    h, kb, z = network["Planck_Js"], network["Boltzmann_J_per_K"], m["z"]
    lo, hi = old["absolute_z_interval"]
    t, J = d["pulse_duration_s"], d["pulse_J_Hz"]
    pulse_area = 2*math.pi*t*J
    odd_remainder = math.sinh(pulse_area)-pulse_area
    probability_remainder = 2*pulse_area*odd_remainder + odd_remainder**2
    temps = d["temperature_list_K"]
    p = [1/(1+math.exp(h*old["marker_gap_Hz"]/(kb*T))) for T in temps]
    ep = d["excited_population_halfwidth_each"]
    a = (1-p[1])/(1-p[0])
    aa = [(1-hp)/(1-cp) for hp,cp in itertools.product((p[1]-ep,p[1]+ep),(p[0]-ep,p[0]+ep))]
    e = d["common_complex_component_halfwidth"]
    t_c = d["cold_total_trace_real"]
    calib = []
    for target, input_trace in zip(d["marker_model_names"],d["excited_traces_real"]):
        corners = [w*x+(1-w)*y for w,x,y in itertools.product((min(aa),max(aa)),
                   (t_c-e,min(1.,t_c+e)),(max(-1.,input_trace-e),min(1.,input_trace+e)))]
        calib.append({"name": target, "trace_nominal":a*t_c+(1-a)*input_trace,
                      "hot_trace_real_interval":[min(corners),max(corners)]})

    rows = []
    for T, base in zip(temps, old["thermal_rows"]):
        beta = h*1e9/(kb*T)
        kernels = [rectangular(bridge.spectrum(network,z,loop)[0],beta,
                               m["total_pinned_gap_Hz"]*1e-9,t*1e9,max(z-lo,hi-z)/z)
                   for loop in (0,1)]
        leading = [pulse_area**2*k for k,_ in kernels]
        errors = [pulse_area**2*r + probability_remainder for _,r in kernels]
        success = sum(leading)/2
        success_e = sum(errors)/2
        rows.append({"T_K":T,"leading_arrival_by_input_rail":leading,
                     "calibration_quadrature_and_Dyson_probability_halfwidth_by_rail":errors,
                     "all_trigger_arrival_interval":[success-success_e,success+success_e],
                     "all_trigger_empty_interval":[1-success-success_e,1-success+success_e]})
    hotbase = old["thermal_rows"][1]
    vmin, vmax = hotbase["V_interval_from_cold_calibration"]
    min_spring, max_spring = hotbase["spring_phase_difference_interval_common"]
    phase = d["clock_and_phase_analysis_max_abs_error_rad"]
    p_direct = rows[1]["leading_arrival_by_input_rail"][0]
    p_direct_err = rows[1]["calibration_quadrature_and_Dyson_probability_halfwidth_by_rail"][0]-probability_remainder
    for row in calib:
        tlo, thi = row["hot_trace_real_interval"]
        tlo_aligned = tlo*math.cos(phase)-e*math.sin(phase)
        thi_aligned = min(1.,thi+e*math.sin(phase))
        row["hot_0_minus_pi_spring_read_interval_pN_per_m"] = [
            min_spring*tlo_aligned, max_spring*thi_aligned]
        qlo = (p_direct-p_direct_err)*vmin*tlo_aligned-probability_remainder
        qhi = (p_direct+p_direct_err)*vmax*thi_aligned+probability_remainder
        sys_e = d["total_nonstatistical_transport_witness_halfwidth_additional"]
        witness = qlo-sys_e
        row["all_trigger_ideal_pulse_witness_nominal_leading"] = p_direct*hotbase["V"]*row["trace_nominal"]
        row["hot_witness_interval_with_all_listed_systematics"] = [witness, qhi+sys_e]
        alpha = d["confidence_one_sided_failure_probability"]
        # Probability of an adverse fluctuation greater than half the expected margin.
        row["trials_Hoeffding_design_half_margin"] = math.ceil(9*math.log(1/alpha)/(2*(witness/2)**2))
        # Second, independent readout of the arrival rate must certify this upper bound.
        cap = .01
        target = witness/2
        row["trials_Bernstein_if_all_registered_arrivals_leq_0p01"] = math.ceil(
            (8*cap + 2*3*target/3)*math.log(1/alpha)/target**2)
        assert witness > 0
    return {"thermal_excited_probabilities":p,"weight_of_cold_measurement":a,
            "weight_range":[min(aa),max(aa)], "pulse_area":pulse_area,
            "unitary_odd_remainder_norm":odd_remainder,
            "Dyson_absolute_probability_or_coherence_remainder":probability_remainder,
            "pulse_rows":rows,"hot_holdouts":calib}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    def rounded(x):
        if isinstance(x,dict):
            return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list):
            return [rounded(v) for v in x]
        return float(format(x,".10g")) if isinstance(x,float) else x
    result = rounded(calc(read("inputs.json")))
    path = ROOT / "results.json"
    if parser.parse_args().check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3758 saved results differ")
        print("3758: two spectral blocks, finite-pulse arrival and all-trigger Bell bounds verified")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
