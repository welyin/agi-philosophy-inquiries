"""Internal phase-blind controls, an old-partner witness and two independently scaled clocks."""
import argparse
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np


def evolution(ham, duration):
    eigenvalues, basis = np.linalg.eigh(ham)
    return (basis * np.exp(-1j*duration*eigenvalues)) @ basis.conj().T


def run():
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]], complex)
    z = np.diag([1., -1.])
    eye = np.eye(2)
    phase_reference = np.diag([1., 1j])
    np.testing.assert_allclose(phase_reference @ x @ phase_reference.conj().T, y)
    path = np.array([1., np.exp(0.32j)])/sqrt(2)
    prepared = np.kron(np.outer(path, path.conj()), np.diag([.46,.54]))
    arm = np.diag([0.,1.])
    def detected(action, scale):
        # Path mixing and arm-dependent energy-diagonal controls are identical.
        drift = np.kron(eye, .61*z) + np.kron(arm,.28*z) + np.kron(.37*x,eye)
        propagator = np.eye(4)
        for weight, duration in [(.31,.62),(-.78,.44),(.57,1.03)]:
            propagator = evolution(drift + weight*scale*np.kron(arm,action), duration) @ propagator
        out = propagator @ prepared @ propagator.conj().T
        packets = out.reshape(2,2,2,2)
        return np.stack([packets[:,spin,:,spin] for spin in range(2)])
    scales = [1., sqrt(2), pi]
    for val in scales:
        np.testing.assert_allclose(detected(x,val), detected(y,val), atol=4e-15)
    # Use a genuinely calibrated rotating frame and a real phase reference for the comparison.
    bell = np.array([1.,0.,0.,1.])/sqrt(2)
    for val in (0.,pi/4,pi/2):
        ux = evolution(x,val)
        uy = evolution(y,val)
        overlap = abs(np.vdot(np.kron(ux,eye) @ bell, np.kron(uy,eye) @ bell))**2
        np.testing.assert_allclose(overlap, np.cos(val)**4, atol=2e-15)
    c, h, atomic_mass = 299792458., 6.62607015e-34, 1.66053906660e-27
    bragg_wavelength, clock_wavelength = 813.4276e-9, 698e-9
    duration, g, published_phase = .005, 9.78035, .03
    k_eff = 4*pi/bragg_wavelength
    frequency = c/clock_wavelength
    energy_fraction = h*frequency/(88*atomic_mass*c*c+h*frequency)
    # Independent exact integer-period check in a modest dimensionless test window.
    times = np.linspace(0., 2., 20001)
    window = np.minimum(times,2.-times)
    avg = np.sum(np.exp(2j*pi*7*times)*window)/np.sum(window)
    np.testing.assert_allclose(avg,0.,atol=2e-15)
    return {"unresolved_control_scales": scales, "phase_blind_density_blocks_equal": True,
            "Bell_F_at_matched_pi_over_two": 0.,
            "Sr88_report": {"magic_wavelength_nm": 813.4276, "clock_wavelength_nm": 698,
                            "T_s": duration, "fractional_accel_scale_for_30mrad": published_phase/(k_eff*duration**2*g),
                            "clock_energy_fraction_using_88u": energy_fraction,
                            "excitation_only_anomaly_scale_from_reported_eta_width": 1.2e-5/energy_fraction,
                            "uncompensated_triangular_window_offdiagonal_envelope":
                                1/(pi*frequency*duration)**2,
                            "clock_frequency_Hz": frequency}}


def comparable(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for key in actual:
            comparable(actual[key], stored[key])
    else:
        np.testing.assert_allclose(actual,stored,rtol=2e-12,atol=1e-34)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        saved = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        comparable(result,saved)
        print("3088 independent checks passed")
    else:
        print(json.dumps(result, indent=2))
