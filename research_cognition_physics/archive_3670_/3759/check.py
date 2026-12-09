"""Repeated local charge transport using the six-cell network of round 3757."""
import argparse
import cmath
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def bridge():
    spec = importlib.util.spec_from_file_location("bridge3755", HERE / "../3755/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observed_window(lo, hi, inputs):
    e = inputs["power_error_in_direct_units"]
    delta = inputs["phase_halfwidth_rad"]
    return [(lo*math.cos(delta)-e/2)/(1+e), (hi+e/2)/(1-e)]


def calculate(inputs):
    reference, network, mobile, pinned = [read(inputs[key]) for key in ("reference", "network", "mobile", "pinned")]
    z = mobile["z"]
    ref_row = next(r for r in pinned["rows"] if r["z"] == z)
    zlo, zhi = ref_row["z_interval_from_cold_flux"]
    old = bridge()
    bare, _ = old.spectrum(network, z, 0)
    plus, _ = old.spectrum(network, z, 1)
    twice, _ = old.spectrum(network, z, 2)
    d0 = dict(bare)
    df = {f: u-d0[f] for f, u in plus}
    assert all(u > -1e-12 for u in df.values())
    for f, u in twice:
        assert abs(u - d0[f] - 4*df[f]) < 1e-10
    t = inputs["pulse_spacing_ns"]
    width = inputs["pulse_width_ns"]
    dt = inputs["timing_halfwidth_ns"]
    assert t - dt >= width
    x = inputs["marker_single_cold"]
    out = []
    for T, r in zip(network["temperatures_K"], reference["thermal_rows"]):
        beta = network["Planck_Js"]*1e9/(network["Boltzmann_J_per_K"]*T)
        v = sum(u/math.tanh(beta*f/2) for f, u in df.items())
        assert math.isclose(v, r["face_variance"], abs_tol=1e-9)
        single_gapped = math.tanh(beta*reference["marker_gap_Hz"]*1e-9/2)
        d_k = old.thermal(network, mobile, bare, T)["spring_softening_magnitude_pN_per_m"][0]
        k2 = old.thermal(network, mobile, twice, T)["spring_softening_magnitude_pN_per_m"][0]
        paths = {"returned": (1., 1.), "degenerate_same": (2*x*x-1, 1.),
                 "degenerate_two_copies": (x*x, x*x), "gapped_same": (1., 1.),
                 "gapped_two_copies": (single_gapped**2, single_gapped**2)}
        static = {}
        for name, (same, echo) in paths.items():
            c = math.exp(-2*v)*same
            static[name] = {"aligned_norm_contrast": c, "echo_norm_contrast": echo,
                            "aligned_contrast_read_interval": observed_window(
                                math.exp(-2*v*zhi/z)*same, math.exp(-2*v*zlo/z)*same, inputs),
                            "echo_contrast_read_interval": observed_window(echo, echo, inputs),
                            "aligned_K0_Kpi_pN_m": [d_k+k2+2*c*d_k, d_k+k2-2*c*d_k],
                            "aligned_Kdifference_pN_m": 4*c*d_k}
        assert static["degenerate_same"]["aligned_contrast_read_interval"][1] < static["degenerate_two_copies"]["aligned_contrast_read_interval"][0]
        vfilter = covariance = commutator_half = err_c = err_d = 0.
        for f, u in df.items():
            omega = 2*math.pi*f
            sinc = math.sin(omega*width/2)/(omega*width/2)
            u = max(0., u)*sinc*sinc
            thermal = u/math.tanh(beta*f/2)
            vfilter += thermal
            covariance += thermal*math.cos(omega*t)
            commutator_half += u*math.sin(omega*t)
            err_c += thermal*omega*dt
            err_d += u*omega*dt
        pulses = {}
        for name, (same, echo) in paths.items():
            cases = {}
            for sign, marker in [(1, same), (-1, echo)]:
                raw = marker * cmath.exp(-vfilter-sign*covariance+1j*sign*commutator_half)
                cases[str(sign)] = {"real": raw.real, "imag": raw.imag, "modulus": abs(raw)}
            pulses[name] = cases
        assert math.isclose(pulses["returned"]["1"]["modulus"]*pulses["returned"]["-1"]["modulus"],math.exp(-2*vfilter))
        out.append({"temperature_K":T, "static_variance":v, "bare_gapped_marker":single_gapped,
                    "single_bridge_K_pN_m":d_k, "two_wind_single_path_K_pN_m":k2,
                    "static": static, "filtered_variance":vfilter,"C_rad2":covariance,
                    "D_rad": commutator_half, "timing_C_abs_error":err_c,"timing_D_abs_error":err_d,
                    "slope_error_z_relative":zhi/z-1,
                    "pulse_shared_field":pulses,"pulse_independent_fields_no_marker":math.exp(-vfilter),
                    "two_equal_clock_log_opposite_vs_same_with_marker_identity":2*covariance})
    fstar = network["f0_Hz"]*1e-9*math.sqrt(32/3)
    base = ref_row["named_mode_single_hop_mean_increment_and_vacuum_ratio"]
    half = inputs["R_count_increment_halfwidth"]
    charge = {}
    for name, scale, q_units in [("one_q_two_faces",1,1),("two_q_one_face",4,2),
                              ("two_single_q_short_kicks_one_ns_apart",2+2*math.cos(2*math.pi*fstar*t),2)]:
        # Third row uses two short link kicks, independently from face pulse waveform.
        err_scale = 4*math.pi*fstar*dt if name.startswith("two_single") else 0.
        obs_interval = [max(0.,scale-err_scale)*base*zlo/z-half,
                        min(4.,scale+err_scale)*base*zhi/z+half]
        qe = q_units*inputs["field_charge_e"]
        charge[name] = {"end_charge_e":qe, "end_charge_read_interval_e":[qe-inputs["charge_meter_error_units_e"],qe+inputs["charge_meter_error_units_e"]],
                        "R_directional_kick_factor":scale,"R_mean_increment":base*scale,
                        "R_increment_read_interval":obs_interval}
    r = list(charge.values())
    assert r[0]["R_increment_read_interval"][1] < r[1]["R_increment_read_interval"][0]
    return {"static_and_delayed":out,"R_mode_GHz":fstar,"charge_controls":charge}


def numbers_match(a,b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(numbers_match(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(numbers_match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-10,rel_tol=1e-9)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate(read("inputs.json"))
    if args.check:
        assert numbers_match(result,read("results.json"))
        print("3759 PASS: repeated marker, charge sector, delayed field and directional readout")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")