"""Four paid emissions with equal marginal spectra on a triangular Talbot kernel."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    h = 6.62607015e-34
    c = 299792458.
    eV = 1.602176634e-19
    atomic_mass = 1.66053906660e-27
    model_mass = 840 * atomic_mass
    # Original printed central geometry and illustrative monokinetic selection.
    period, length, speed = 991e-9, .38, 190.
    T = length / speed
    dmax = length*h / (model_mass*speed*period)
    time_T = np.array([.2,.4,1.6,1.8])
    offsets = dmax * (1-abs(1-time_T))
    wavelength = .8*dmax
    wave_number = 2*math.pi / wavelength
    energy = h*c/(wavelength*eV)
    mass_eV = model_mass*c**2/eV
    directions, weights = np.polynomial.legendre.leggauss(48)
    lanes = {}
    for name, signs in (("parallel_pair_axes", (1,-1,1,-1)),
                        ("reversed_pair_axes", (1,-1,-1,1))):
        phase = wave_number * math.fsum(s*d for s,d in zip(signs,offsets))
        fringe = np.dot(weights,np.exp(1j*directions*phase)).real/2
        np.testing.assert_allclose(fringe, np.sinc(phase/np.pi), atol=8e-14)
        momentum = np.r_[0., np.cumsum(signs)] * -energy  # cP along the private first axis
        remaining = mass_eV - np.arange(5)*energy
        rest = np.sqrt((remaining-abs(momentum))*(remaining+abs(momentum)))
        kinetic = momentum**2 / (remaining+rest)
        mass_drop = np.arange(5)*energy + kinetic
        assert np.all(np.diff(mass_drop)>0)
        assert momentum[0]==momentum[-1]==0 and kinetic[-1]==0
        np.testing.assert_allclose(-np.diff(momentum), np.array(signs)*energy)
        lanes[name] = {"normalized_first_harmonic":round(float(fringe),12),
                       "total_four_photon_energy_eV":round(4*energy,10),
                       "intermediate_cP_in_photon_energy_units":list(map(int, np.rint(momentum/energy))),
                       "intermediate_kinetic_energy_eV":[float(format(x,'.9g')) for x in kinetic],
                       "angular_correlation_of_first_and_third":signs[0]*signs[2]}
    assert lanes["parallel_pair_axes"]["normalized_first_harmonic"] == 1
    assert abs(lanes["reversed_pair_axes"]["normalized_first_harmonic"]) == 0
    assert lanes["parallel_pair_axes"]["intermediate_kinetic_energy_eV"] == lanes["reversed_pair_axes"]["intermediate_kinetic_energy_eV"]
    dt, dk, dangle, tail = .001,.001,.002,.001
    error = wave_number*dmax*(4*(1+dk)*dt+sum(offsets/dmax)*
                 (dk+2*(1+dk)*math.sin(dangle/2))) + 2*tail
    # A finite one-photon sample, or a mixture with empty trials, attains the envelope.
    for probability in (0,.25,.5,1):
        first = 1-probability+probability*np.dot(weights,np.cos(np.pi*directions))/2
        np.testing.assert_allclose(1-first, probability, atol=8e-14)
    return {"model_geometry":{"grating_period_nm":991, "spacing_m":length, "speed_m_s":speed,
                     "illustrative_mass_u":840,"T_seconds":T,"dmax_nm":round(dmax*1e9,8),
                     "four_times_in_T":time_T.tolist(), "wavelength_nm":round(wavelength*1e9,8),
                     "photon_energy_eV":round(energy,10)},
            "four_pulse_models":lanes,
            "conditional_wave_packet_budget":{"dt_over_T":dt,"dk_over_k":dk,"angle_rad":dangle,
                 "whole_history_tail":tail,"max_first_harmonic_error":round(error,9)},
            "saturated_isotropic_energy_bound_coefficient":round(1/math.pi,12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    dest = HERE / "independent_results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("2041 independent results differ")
    else:
        dest.write_bytes(payload)
    print("2041 independent",hashlib.sha256(payload).hexdigest()[:12])
