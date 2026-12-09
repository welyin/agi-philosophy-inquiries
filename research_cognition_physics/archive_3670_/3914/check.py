"""Two finite-duration current pulses coupled to the same 6^3 magnetic face."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def spectrum(device, impedance):
    size = device["cells_per_axis"]
    freqs, weights = [], []
    for k in itertools.product(range(size), repeat=3):
        if not any(k):
            continue
        deriv = 2 * np.sin(np.pi*np.array(k)/size)
        curl = np.cross(deriv, np.eye(3)).T
        stiffness = curl.T @ np.diag(1 + device["lambda"]*deriv**2) @ curl
        eig, modes = np.linalg.eigh(stiffness)
        for s in (1, 2):
            freq_ratio = math.sqrt(eig[s])
            freqs.append(device["f0_Hz"]*freq_ratio)
            weights.append(impedance*abs((curl @ modes[:, s])[0])**2 /
                           (2*size**3*freq_ratio))
    return np.array(freqs), np.array(weights)


def hann_carrier(freq, carrier, duration, center, angle, amplitude):
    def window(x):
        return np.sinc(x) + (np.sinc(x+1) + np.sinc(x-1))/2
    return amplitude*np.exp(2j*np.pi*freq*center)*(
        np.exp(1j*angle)*window(duration*(freq-carrier))
        + np.exp(-1j*angle)*window(duration*(freq+carrier)))


def run(d):
    device, cal = read(HERE/d["neutral"]), read(HERE/d["calibration"])
    original = read(HERE/d["field_results"])
    f, weights = spectrum(device,d["z"])
    assert len(f)==430
    h, kb = device["Planck_Js"], device["Boltzmann_J_per_K"]
    carrier, duration = d["carrier_Hz"],d["duration_s"]
    a = np.sqrt(weights)*hann_carrier(f,carrier,duration,0.,0.,d["early_strength"])
    selected = np.isclose(f,carrier,rtol=1e-12)
    results = {"frequency_line_weight": float(weights[selected].sum()),
               "source_single_pulse_energy_over_h_GHz": float(np.sum(f*abs(a)**2)/1e9),
               "source_peak_effective_current_bound_A":
                   4*cal["charge_quantum_C"]*d["early_strength"]/duration}
    for t_index, temp in enumerate(device["temperatures_K"],1):
        nth = 1/np.expm1(h*f/(kb*temp))
        var = float(weights @ (1+2*nth))
        expected = original["rows"][0]["face_variance_at_0_cold_hot_rad2"][t_index]
        assert math.isclose(var,expected,rel_tol=1e-8)
        rows = {}
        for label, phi in (("zero",0),("right_angle",np.pi/2),("eighth_turn",np.pi/4),
                           ("reflected_eighth_turn",3*np.pi/4),("reflected_zero",np.pi)):
            b = np.sqrt(weights)*hann_carrier(f,carrier,duration,d["center_delay_s"],
                                              phi,d["late_strength"])
            common = a.conj()*b
            thermal_visibility = math.exp(-float((1+2*nth) @ abs(b)**2)/2)
            signed_phase = float(4*np.sum(common.imag))
            energy = float(4*f @ common.real/1e9)
            energies = [float(f @ abs(sign*a+b)**2/1e9) for sign in (1,-1)]
            assert math.isclose(energies[0]-energies[1],energy,abs_tol=2e-13)
            thermal_var = np.sum((f/1e9)**2*nth*(nth+1))
            variance_sum = float(2*thermal_var + 2*np.sum((f/1e9)**2*(2*nth+1)*
                                                          (abs(a)**2+abs(b)**2)))
            rows[label] = {"plus_minus_phase_rad":signed_phase,
                "thermal_visibility":thermal_visibility,"signed_energy_difference_over_h_GHz":energy,
                "end_energies_above_thermal_over_h_GHz":energies,"paired_variance_GHz2":variance_sum}
        nom,other=rows["eighth_turn"],rows["reflected_eighth_turn"]
        difference=abs(nom["signed_energy_difference_over_h_GHz"]-
                       other["signed_energy_difference_over_h_GHz"])
        assert abs(nom["plus_minus_phase_rad"]-other["plus_minus_phase_rad"])<2*d["phase_error_rad"]
        margin=difference/2-d["energy_difference_error_over_h_GHz"]
        assert margin>0
        sample=math.ceil(max(nom["paired_variance_GHz2"],other["paired_variance_GHz2"])/
                         (d["confidence_failure"]*margin**2))
        results[str(temp)]={"rows":rows,"raw_face_variance":var,
                            "conservative_energy_shots_per_polarity":sample}
    return results


def check(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b: check(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=run(read(HERE/"inputs.json"))
    if args.check:
        check(out,read(HERE/"results.json"))
        print("3914 all 430 modes and signed field energy checked")
    else:
        print(json.dumps(out,indent=2))
