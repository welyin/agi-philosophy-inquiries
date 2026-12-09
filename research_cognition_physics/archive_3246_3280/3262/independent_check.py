"""Weak resonant fluorescence of a SAW-driven dot; all linewidths in cycles/s."""
import argparse
import json
from math import cos, pi, sin
from pathlib import Path
import numpy as np


def bessel_table(chi, sampling=512):
    phases = 2*pi*np.arange(sampling)/sampling
    return np.fft.fft(np.exp(1j*chi*np.sin(phases))).real / sampling


def scattered(chi, detuning, hwhm, cut):
    bessel = bessel_table(chi)
    indices = np.arange(-cut,cut+1)
    coefficients = bessel[indices]/(hwhm - 1j*(detuning+indices))
    amplitude = bessel[indices[:,None]+indices[None,:]] @ coefficients
    power = abs(amplitude)**2
    denom = np.vdot(coefficients,coefficients).real
    # -n is the number of acoustic quanta transferred to one optical photon.
    first = np.sum(indices*abs(coefficients)**2)
    first -= chi*np.vdot(coefficients[:-1],coefficients[1:]).real
    assert abs(denom - sum(power)) < 2e-12
    assert abs(first + np.dot(indices,power)) < 3e-12
    return amplitude, float(first/denom), float(denom)


def calculate():
    frequency = 1.05e9
    slope = 3e21
    width = .5e9/frequency
    planck = 6.62607015e-34
    electron_volt = 1.602176634e-19
    quantum_uev = planck*frequency/electron_volt*1e6
    settings = []
    for pm in (.4,1.):
        chi = slope * (pm*1e-12) / frequency
        apart = {}
        for detuning in (-1.,0.,1.):
            amp, gain, denominator = scattered(chi,detuning,width,38)
            opposite, gain_opposite, _ = scattered(-chi,detuning,width,38)
            parity = (-1.)**np.arange(-38,39)
            assert np.allclose(opposite,parity*amp,atol=1e-12)
            assert abs(gain_opposite-gain) < 1e-12
            assert abs(gain-scattered(chi,detuning,width,25)[1]) < 1e-12
            apart[str(int(detuning))] = {"mean_acoustic_quanta_to_one_photon":gain,
                                         "energy_gain_micro_eV":gain*quantum_uev}
        assert abs(apart["-1"]["energy_gain_micro_eV"] + apart["1"]["energy_gain_micro_eV"]) < 1e-11
        settings.append({"displacement_pm":pm, "chi":chi, "detuning_in_SAW_units":apart})
    low,high=2.,3.
    for _ in range(55):
        mid=(low+high)/2
        if bessel_table(mid)[0]>0:
            low=mid
        else:
            high=mid
    first_zero=(low+high)/2
    chi_star=first_zero/4
    omega=2*pi*frequency
    time=pi/omega
    # Conditional on a given cascade delay; average the unrecorded RF launch phase.
    phi=2*pi*np.arange(1024)/1024
    receipts={}
    for sign in [1,-1]:
        differential_chi=chi_star*(1-sign)
        differential_phase=differential_chi*(np.cos(phi)-np.cos(phi+omega*time))
        value=abs(np.exp(1j*differential_phase).mean())
        assert abs(value-abs(bessel_table(2*differential_chi*sin(omega*time/2))[0]))<1e-12
        receipts[str(sign)]=value
    calibration_error=.05
    timing_error=20e-12
    same_bound=1-(first_zero*calibration_error)**2/4
    opposite_bound=first_zero*(1-(1-calibration_error)*cos(pi*frequency*timing_error))
    return {"SAW_Hz":frequency,"reconstructed_FWHM_Hz":1e9,"mechanical_quantum_micro_eV":quantum_uev,
            "modal_generalized_force_difference_magnitude_pN":planck*slope*1e12,
            "width_assumes_homogeneous":True,"conditional_spectral_means":settings,
            "differential_cascade_proposal":{"frequency_Hz":frequency,"delay_ns":time*1e9,
                                             "nominal_displacement_pm":chi_star*frequency/slope*1e12,
                                             "per_arm_chi":chi_star,"J0_first_zero":first_zero,
                                             "visibility_by_relative_sign":receipts,
                                             "fractional_chi_allowed_each":calibration_error,
                                             "maximum_delay_error_ps":timing_error*1e12,
                                             "same_sign_minimum_visibility":same_bound,
                                             "opposite_sign_maximum_visibility":opposite_bound}}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return 0. if abs(value)<1e-13 else float(f"{value:.12g}")
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(calculate())
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
        print("3262 independent check passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

