"""Finite moving-wall charge transfer spectra and continuous force sum rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spectrum(cfg, size):
    lo, hi = cfg["radius_interval"]
    mass = cfg["reduced_mass"]
    k = cfg["inverse_radius_energy_scale"]
    c = cfg["constant_gap_offset"]
    spacing = (hi-lo)/(size+1)
    radius = lo + spacing*np.arange(1, size+1)
    kinetic = (2*np.eye(size)-np.eye(size,k=1)-np.eye(size,k=-1))/(2*mass*spacing**2)
    elastic = cfg["spring_curvature"]*(radius-cfg["spring_rest_radius"])**2/2
    coulomb = lambda charge: (charge+1)**2/6 + charge**2*(5/6 - 1/radius)
    high, low = [kinetic+np.diag(elastic+coulomb(n)) for n in (-4, 2)]
    gap = c-k/radius
    np.testing.assert_allclose(high-low, np.diag(gap), atol=2e-12)
    eh, vh = np.linalg.eigh(high)
    el, vl = np.linalg.eigh(low)
    overlap = (vh.T @ vl)**2
    np.testing.assert_allclose(overlap.sum(axis=1), 1, atol=1e-12)
    release = eh[:,None] - el[None,:]
    exposure = cfg["ramsey_exposure"]
    rows = {}
    for side, energies, basis, ham, sign in [
        ("release_from_high",eh,vh,high,-1), ("absorption_from_low",el,vl,low,1)
    ]:
        boltzmann = np.exp(-cfg["inverse_temperature"]*(energies-energies[0]))
        boltzmann /= boltzmann.sum()
        weights = overlap*(boltzmann[:,None] if sign<0 else boltzmann[None,:])
        prob_b = (basis**2) @ boltzmann
        avg_t = np.sum(boltzmann*np.sum(basis*(kinetic@basis),axis=0))
        centered = release-c
        mean = np.sum(weights*release)
        force = k * np.sum(prob_b/radius**2)
        force_spectrum = np.sum(weights*centered**2)/k
        classical = np.sum(prob_b*(gap-c)**3)
        correction = sign*(np.sum(weights*centered**3)-classical)
        fd_exact = -.5*(gap[:,None]-gap[None,:])**2*ham
        corr_check = np.sum(boltzmann*np.sum(basis*(fd_exact@basis),axis=0))
        continuum = .5*k*k/mass*np.sum(prob_b/radius**4)
        np.testing.assert_allclose([mean, force_spectrum, correction],
                                   [gap@prob_b,force,corr_check],rtol=3e-7,atol=1e-8)
        real = np.sum(weights*np.cos(exposure*centered))
        approx = 2*(1-real)/(k*exposure**2)
        fourth = np.sum(weights*centered**4)
        fourth_upper = (k*k/lo**2 + k/(mass*lo**3) +
                        k*np.sqrt(2*mass*avg_t)/(mass*lo**2))**2
        noise = 2*cfg["quadrature_abs_error"]/(k*exposure**2)
        assert 0 <= force-approx <= exposure**2*fourth/(12*k)
        assert fourth < fourth_upper
        rows[side] = {"spectral_mean":mean, "instantaneous_mean_force_increase_low_minus_high":force,
                      "force_using_squared_shifted_mean_only": (mean-c)**2/k,
                      "third_recoil_absolute":correction, "continuum_double_commutator":continuum,
                      "fourth_moment":fourth, "mean_kinetic":avg_t,
                      "finite_exposure_centered_real_quadrature":real,
                      "lower_readout_no_meter_error":approx,
                      "continuum_force_enclosure_with_registered_meter_error":
                          [approx-noise, approx+noise+exposure**2*fourth_upper/(12*k)]}
        if sign < 0:
            shifted = []
            for impulse in (1.0, 2.0):
                kicked = vh.T @ (np.exp(1j*impulse*radius)[:,None]*vl)
                opposed = vh.T @ (np.exp(-1j*impulse*radius)[:,None]*vl)
                np.testing.assert_allclose(abs(kicked)**2, abs(opposed)**2, atol=2e-13)
                kick_weights = boltzmann[:,None]*abs(kicked)**2
                recoil = impulse**2/(2*mass)
                shifted.append(np.sum(kick_weights*(centered+recoil)**2))
            force_intercept = (4*shifted[0]-shifted[1])/(3*k)
            kinetic_slope = mass*(shifted[1]-shifted[0])/6
            rows[side]["opposed_kicks_have_same_line_weights"] = True
            rows[side]["two_magnitudes_force_intercept"] = force_intercept
            rows[side]["two_magnitudes_kinetic_slope"] = kinetic_slope
            mean_b2 = prob_b @ radius**2
            field = cfg["angular_control_qBa2"]
            rows[side]["separate_registered_field_angular_control"] = {
                "mean_transfer_in_hbar": 2*field*(mean_b2-1),
                "constant_compensation_minimum_rms_in_hbar":
                    2*field*np.sqrt(prob_b @ radius**4 - mean_b2**2)}
            np.testing.assert_allclose(force_intercept,force,atol=0.001)
    return rows


def run(cfg):
    prior = json.loads((HERE/cfg["capacitor_source"]).read_text(encoding="utf-8-sig"))
    assert prior["positive_heat_transition"]["delta_radial_force_in_delta_per_a"] == 3
    checked = {str(n):spectrum(cfg,n) for n in cfg["interior_grid_counts"]}
    # Dirichlet walls give a first-order boundary contribution to the
    # squared central-difference momentum after a sudden kick.
    kick_errors = [abs(x["release_from_high"]["two_magnitudes_kinetic_slope"]-
                       x["release_from_high"]["mean_kinetic"]) for x in checked.values()]
    assert kick_errors[1] < .60*kick_errors[0] and kick_errors[2] < .60*kick_errors[1]
    assert kick_errors[-1] < .025
    for side in ("release_from_high","absorption_from_low"):
        errors = [abs(row[side]["third_recoil_absolute"]-row[side]["continuum_double_commutator"])
                  for row in checked.values()]
        assert errors[1]<.32*errors[0] and errors[2]<.32*errors[1]
    return {"round":2510,"grids":checked}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,(np.floating,float)):
        return round(float(value),6)
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    data=(json.dumps(clean(run(cfg)),indent=2,sort_keys=True)+"\n").encode("utf-8")
    dest=HERE/"results.json"
    if opts.check:
        if json.loads(dest.read_bytes())!=json.loads(data):
            raise SystemExit("2510 result mismatch")
    else:
        dest.write_bytes(data)
    print("2510 main",hashlib.sha256(data).hexdigest()[:12])
