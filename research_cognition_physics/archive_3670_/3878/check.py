"""Crossed quantum-noise and Newtonian-source readout on a four-mirror interferometer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def one_setting(f, force_scale, gain, noise, x, hbar, rotor_multiplier=1):
    mass=noise["mass_kg"]
    c=noise["c_m_per_s"]
    finesse=noise["finesse"][0]
    arm=noise["arm_length_m"]
    power=noise["input_power_W"][0]*noise["power_gain"][0]
    wavelength=noise["wavelength_m"]
    omega=2*math.pi*f
    pole=c/(4*finesse*arm)
    cavity=1/(1+(f/pole)**2)
    beta=noise["injection_efficiency"][0]*(1-noise["cavity_loss"][0]*cavity)
    shot=math.pi*hbar*wavelength*c/(power*(4*finesse)**2*cavity)
    recoil=(4*finesse/mass)**2*hbar*power*cavity/(math.pi**5*wavelength*c*f**4)
    assert math.isclose(math.sqrt(shot*recoil),4*hbar/(mass*omega**2),rel_tol=1e-13)
    small=((1-x)/(1+x))**2
    large=1/small
    mixing=np.array([[small-1,large-1],[large-1,small-1]])
    ds=mixing@np.array([shot,recoil])*gain**2*beta
    X,Y=np.linalg.solve(mixing,ds)
    peak=gain*rotor_multiplier*force_scale/omega**2
    hz_ratio=peak**2/math.sqrt(X*Y)
    normalized=4*beta*omega**2*hz_ratio
    inferred=math.sqrt(normalized*hbar/mass)
    assert math.isclose(inferred,rotor_multiplier*force_scale,rel_tol=1e-13)
    return {"f_Hz":f,"beta":beta,"peak_counts":peak,"psd_differences_count2_per_Hz":ds.tolist(),
        "X_Y_count2_per_Hz":[float(X),float(Y)],"line_peak_squared_over_noise_Hz":hz_ratio,
        "line_acceleration_if_quantum_model_m_s2":inferred,
        "no_absolute_optical_gain_combination":normalized,"matrix_condition_number":float(np.linalg.cond(mixing))}

def compute(cfg):
    noise=read(HERE/cfg["noise_inputs"])["physical_scales"]
    src=read(HERE/cfg["rotor_inputs"])
    hbar=cfg["h_SI"]/(2*math.pi)
    g=cfg["example_digitizer_gain_count_per_m"]
    fields=[4*math.pi**2*src["arm_m"]*v for v in src["table3_realistic_strain_times_signal_hz_squared_near_far"]]
    rows={}
    for lab,field in zip(("near","far"),fields):
        pairs=[one_setting(f,field,g,noise,cfg["example_x"],hbar) for f in cfg["signal_Hz"]]
        for a in pairs:
            changed=one_setting(a["f_Hz"],field,3*g,noise,cfg["example_x"],hbar)
            assert math.isclose(changed["line_peak_squared_over_noise_Hz"],a["line_peak_squared_over_noise_Hz"],rel_tol=1e-13)
            indistinct=one_setting(a["f_Hz"],field,2*g,noise,cfg["example_x"],hbar/4,0.5)
            np.testing.assert_allclose(indistinct["psd_differences_count2_per_Hz"],a["psd_differences_count2_per_Hz"],rtol=1e-13,atol=0)
            assert math.isclose(indistinct["peak_counts"],a["peak_counts"],rel_tol=1e-13)
        p,q=pairs
        forecast=p["line_peak_squared_over_noise_Hz"]*(p["f_Hz"]/q["f_Hz"])**2*p["beta"]/q["beta"]
        assert math.isclose(forecast,q["line_peak_squared_over_noise_Hz"],rel_tol=1e-13)
        rows[lab]={"design":pairs,"second_setting_predicted_from_first_Hz":forecast}
    specs=cfg["individual_engineering_relative_tolerances"]
    def envelope(s):
        return ((1+s*specs["beta"])*(1+s*specs["amplitude"])**2/
            ((1-s*specs["I"])**2*math.sqrt((1-s*specs["X"])*(1-s*specs["Y"]))))
    return {"model_only":rows,"input_source_acceleration_m_s2":fields,
            "far_over_near_line_noise_ratio_at_same_f":(fields[1]/fields[0])**2,
            "partial_identification_MG2_over_hbar_relative_interval":[envelope(-1),envelope(1)],
            "one_boxcar_power_response_at_high_line":float(np.sinc(max(cfg["signal_Hz"])/cfg["design_attempt_rate_Hz"])**2)}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute(read(HERE/"inputs.json"))
    path=HERE/"results.json"
    if args.check:
        assert read(path)==result
        print("3878 verified: shot and recoil, gain-free near/far and cross-frequency ratios, undetermined scale")
    else:
        with path.open("x",encoding="utf8") as f:
            f.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
