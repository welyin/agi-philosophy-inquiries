"""Two spherical E1 samples, net power and independently measurable mutual coherence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def phase(x):
    return x + math.atan(1 / x)


def second_radius(x, gap):
    lo, hi = x, x + gap + math.pi
    for _ in range(80):
        mid = (lo + hi) / 2
        if phase(mid) < phase(x) + gap:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def samples(delta):
    q = np.exp(1j * delta)
    return np.array([[1, 1], [q, q.conjugate()]], dtype=complex)


def calculate():
    eye = np.eye(2)
    net = np.diag([1., -1.])
    incoming = np.diag([0., 1.])
    powers = []
    for coeff in [np.array([1., 0.]), np.array([1+1j, -1j])]:
        fields = samples(math.pi/4) @ coeff
        powers.append([round(float(x), 10) for x in
                       (abs(fields[0])**2, abs(fields[1])**2, (coeff.conj() @ net @ coeff).real,
                        abs(coeff[0])**2, abs(coeff[1])**2)])
    assert powers == [[1, 1, 1, 1, 0], [1, 1, 1, 2, 1]]
    q = samples(math.pi / 2)
    assert np.allclose((q.conj().T @ q - 2*net) / 4, incoming)
    # Matrix identity implies the result for every positive mode coherence matrix.
    density = np.array([[1.8, .3+.4j], [.3-.4j, .8]])
    assert np.min(np.linalg.eigvalsh(density)) > 0
    for delta in (.1, .6, 1.2, 2.8):
        s = samples(delta)
        measured = s @ density @ s.conj().T
        probe = np.array([-np.exp(1j*delta), 1])
        reconstructed = (probe @ measured @ probe.conj()).real / (4*math.sin(delta)**2)
        assert math.isclose(reconstructed, density[1, 1].real)
    # Reduced Hankel wave; its conserved current is unity for all measurement radii.
    for x in (.1, .7, 4., 12.):
        h = (1+1j/x)*np.exp(1j*x)
        dh = (1j-1/x-1j/x**2)*np.exp(1j*x)
        assert math.isclose(float((h.conjugate()*dh).imag), 1., abs_tol=2e-11)
    radii = {}
    for name, delta in (("quarter", math.pi/2), ("blind", math.pi)):
        x = second_radius(1., delta)
        radii[name] = {"kr2": round(x, 10), "gap_in_wavelengths": round((x-1)/(2*math.pi), 10)}
        assert abs(phase(x) - phase(1) - delta) < 1e-13
    phase_far_rule = phase(1 + math.pi/2) - phase(1)
    return {
        "round": 2353,
        "same_readings_rows_I1_I2_net_out_in": powers,
        "zero_mean_mixed_example_incoming_mode_power": float(density[1, 1].real),
        "kr1_equal_one": radii,
        "naive_quarter_wavelength_phase_gap_rad_at_kr1_one": round(phase_far_rule, 10),
        "naive_quarter_wavelength_field_matrix_condition": round(float(np.linalg.cond(samples(phase_far_rule))), 10),
        "quarter_phase_field_matrix_condition": round(float(np.linalg.cond(q)), 10),
        "calibrated_intensity_errors_0p01_each_and_net_0p01_incoming_absolute_bound": .01
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        if file.read_bytes() != payload:
            raise SystemExit("2353 independent result mismatch")
    else:
        with file.open("xb") as output:
            output.write(payload)
    print("2353 independent", hashlib.sha256(payload).hexdigest()[:12])
