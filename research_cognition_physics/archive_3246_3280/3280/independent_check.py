"""Real-space Gauss solve and impulse propagation, plus gauge-invariant return interference."""
import argparse
import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE = Path(__file__).resolve().parent


def gradient(f):
    return np.array([np.roll(f, -1, axis) - f for axis in range(3)])


def divergence(e):
    return sum(np.roll(e[axis], 1, axis) - e[axis] for axis in range(3))


def laplacian(f):
    return divergence(gradient(f))


def curl(e, adjoint=False):
    def diff(f, axis):
        return np.roll(f, 1 if adjoint else -1, axis) - f

    result = []
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        value = diff(e[j], i) - diff(e[i], j)
        result.append(-value if adjoint else value)
    return np.array(result)


def gauss_field(rho):
    """Conjugate gradients on the mean-zero subspace, with no spectral propagator."""
    phi = np.zeros_like(rho)
    residual = rho.copy()
    direction = residual.copy()
    for _ in range(rho.size):
        old_norm = np.vdot(residual, residual)
        image = laplacian(direction)
        step = old_norm / np.vdot(direction, image)
        phi += step * direction
        residual -= step * image
        new_norm = np.vdot(residual, residual)
        if new_norm < 1e-28:
            break
        direction = residual + (new_norm / old_norm) * direction
    else:
        raise ValueError("Gauss solve did not converge")
    return gradient(phi)


def impulse(e, u, k, time, terms):
    """Time Taylor recurrence for dE/dt=-K curl*B and dB/dt=U curl E."""
    electric, magnetic = e.copy(), np.zeros_like(e)
    de, db = electric.copy(), magnetic.copy()
    for n in range(1, terms + 1):
        de, db = -k*time/n * curl(db, adjoint=True), u*time/n * curl(de)
        electric += de
        magnetic += db
    return electric, magnetic


def oscillator_modes(length, u, k):
    angles = 2*np.pi*np.arange(length)/length
    momenta = np.meshgrid(angles, angles, angles, indexing="ij", sparse=True)
    d = [np.exp(1j*x)-1 for x in momenta]
    h = sum(abs(x)**2 for x in d)
    omega = np.sqrt(u*k*h)
    keep = h > 0
    pxx = 1 - np.divide(abs(d[0])**2, h, out=np.zeros_like(h), where=keep)
    pxx[~keep] = 0
    return momenta, d, omega, pxx, keep


def sideband_sum(weights, omega, time):
    """Group degenerate modes; explicitly sum the oscillator number probabilities."""
    groups, indices = np.unique(np.round(omega, 12), return_inverse=True)
    intensities = np.bincount(indices, weights=weights)
    amplitude = 1.0 + 0j
    for frequency, intensity in zip(groups, intensities):
        term = complex(np.exp(-intensity))
        total = term
        for occupation in range(1, 17):
            term *= intensity/occupation * np.exp(-1j*frequency*time)
            total += term
        amplitude *= total
    return amplitude


def calculate():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    length, u, k = cfg["L"], cfg["U"], cfg["K"]
    volume = length**3
    charge = cfg["kick"]
    time = cfg["elapsed_time"]
    ip = (0, 0, 0)
    charge_before = np.zeros((length,)*3)
    charge_before[ip] = charge
    charge_before[-cfg["initial_separation"], 0, 0] = -charge
    link = np.zeros((3,)+(length,)*3)
    link[(0,)+ip] = charge
    charge_after = charge_before + divergence(link)
    before, after = gauss_field(charge_before), gauss_field(charge_after)
    field_work = lambda e: float(u/2*np.sum(e**2))
    static_work = field_work(after) - field_work(before)
    longitudinal = after-before
    uniform = np.mean(link, axis=(1, 2, 3), keepdims=True)
    transverse = link-longitudinal-uniform
    harmonic_work = u*charge**2/(2*volume)
    transverse_work = field_work(transverse)
    kick_work = field_work(before+link)-field_work(before)
    np.testing.assert_allclose(static_work+harmonic_work+transverse_work, kick_work, atol=2e-13)
    assert np.max(np.abs(divergence(transverse))) < 1e-13
    e, b = impulse(link, u, k, time, cfg["propagator_terms"])
    energy_residual = field_work(e) + k/2*np.sum(b**2) - field_work(link)
    gauss_residual = np.max(abs(divergence(before+e)-charge_after))
    assert max(abs(energy_residual), gauss_residual) < 2e-11
    momenta, d, omega, pxx, keep = oscillator_modes(length, u, k)
    sine_kernel = time*np.sinc(omega*time/np.pi)
    probes = []
    for p in cfg["plaquettes_xy"]:
        phase = np.exp(1j*sum(angle*x for angle, x in zip(momenta, p)))
        value = np.mean(-charge*u*d[1]*sine_kernel*phase).real
        local = b[(2,)+tuple(p)]
        np.testing.assert_allclose(local, value, atol=2e-11)
        probes.append({"site":p,"B_xy_hop_minus_stay":float(local),"direct_mode_sum":float(value)})

    # Commuting faces have the same vacuum noise on both displaced branches.
    faces = np.array(cfg["plaquettes_xy"])
    flux_power = (abs(d[0])**2 + abs(d[1])**2)*u/2
    vacuum_power = np.divide(flux_power, omega, out=np.zeros_like(omega), where=keep)
    covariance = np.zeros((len(faces), len(faces)))
    for i, left in enumerate(faces):
        for j, right in enumerate(faces):
            angle = sum(q*z for q, z in zip(momenta, left-right))
            covariance[i, j] = np.mean(vacuum_power*np.cos(angle))
    signal = np.array([item["B_xy_hop_minus_stay"] for item in probes])
    distance = sqrt(signal @ np.linalg.solve(covariance, signal))

    freq = omega[keep]
    weights = charge**2*u/(2*volume) * pxx[keep]/freq
    np.testing.assert_allclose(weights @ freq, transverse_work, atol=2e-13)
    count = float(np.sum(weights))
    sigma = cfg["uniform_momentum_sigma"]
    free_loss = (u*time*charge*sigma)**2/(2*volume)
    oscillator_log = np.sum(weights*np.expm1(-1j*freq*time))
    echo = np.exp(-1j*(static_work+harmonic_work)*time - free_loss + oscillator_log)
    # Integrate the physical free particle's initial momentum distribution separately.
    nodes, quadrature = hermgauss(16)
    dp = charge/np.sqrt(volume)
    free_energies = u*(dp**2/2 + np.sqrt(2)*sigma*nodes*dp)
    numeric_free = np.sum(quadrature*np.exp(-1j*free_energies*time))/np.sqrt(np.pi)
    number_sum = np.exp(-1j*static_work*time)*numeric_free*sideband_sum(weights, freq, time)
    np.testing.assert_allclose(echo, number_sum, atol=3e-13)
    p = cfg["initial_hop_probability"]
    base = (1-p)**2+p**2
    modulation = 2*p*(1-p)*abs(echo)
    return {
        "static": {"energy_before":field_work(before), "energy_after":field_work(after),
                   "separation_work":static_work,"mean_kick_work":kick_work,
                   "transverse_excess":transverse_work,"harmonic_recoil":harmonic_work},
        "flux_after_hop":probes,
        "joint_two_face_readout":{"vacuum_covariance":covariance.tolist(),
                                 "separation_in_noise_units":distance,
                                 "balanced_classification_success":(1+erf(distance/sqrt(8)))/2},
        "real_space_residuals":{"Gauss_max_abs":float(gauss_residual),
                                "field_energy_abs":float(abs(energy_residual))},
        "transverse_number":{"mean":count, "zero_probability":float(np.exp(-count)),
                             "one_probability":float(count*np.exp(-count))},
        "gauge_link_return":{"echo_real":float(echo.real),"echo_imag":float(echo.imag),
                             "echo_modulus":float(abs(echo)),"phase_radians":float(np.angle(echo)),
                             "free_mode_minus_log_modulus":free_loss,
                             "direct_sum_abs_error":float(abs(echo-number_sum)),
                             "target_after_second_equal_pulse":float(2*p*(1-p)*(1+echo.real)),
                             "source_return_at_zero_control_phase":float(base+2*p*(1-p)*echo.real),
                             "return_probability_min":float(base-modulation),
                             "return_probability_max":float(base+modulation),
                             "fringe_visibility":float(modulation/base),
                             "dephased_return_probability":base}
    }


def compare(got, saved):
    if isinstance(got, dict):
        assert got.keys() == saved.keys()
        for key in got:
            compare(got[key], saved[key])
    elif isinstance(got, list):
        assert len(got) == len(saved)
        for a, b in zip(got, saved):
            compare(a, b)
    else:
        np.testing.assert_allclose(got, saved, atol=2e-11, rtol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    target = HERE/"independent_results.json"
    if args.check:
        compare(results, json.loads(target.read_bytes()))
        print("3280 independent: real-space Gauss, flux, recoil and return interference verified")
    else:
        target.write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")
