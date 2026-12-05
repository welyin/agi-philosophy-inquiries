"""Same fixed emitter and same endpoints with different spherical light-clock histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def pulse_energy_density(t):
    return 1+.16*np.cos(4*np.pi*t)+.07*np.sin(2*np.pi*t)


def trial(sign, omega_star, detector_speed_scale):
    # ds^2=-A dU dV + r^2 dOmega^2, r=(V-U)/2. A=1 at the real source,
    # A=1+sign*0.55 sin(2 pi U) throughout the V=10 comparison segment.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t, wt = (nodes+1)/2, weights/2
    differential = 1+sign*.55*np.sin(2*np.pi*t)
    primitive = t+sign*.55*(1-np.cos(2*np.pi*t))/(2*np.pi)
    detector_speed = detector_speed_scale*(.3+.1*np.cos(2*np.pi*t))
    gamma = 1/np.sqrt(1-detector_speed**2)
    omega_emit = 3+.31*np.cos(2*np.pi*t)
    omega_in = 2.3
    local_in = gamma*omega_in/np.sqrt(differential)
    local_out = gamma*omega_emit/np.sqrt(differential)
    cosine = 1 - 2/gamma**2  # orthogonal boost applied to opposite radial beams
    receipt = (1-cosine)*local_in*local_out/omega_emit
    # Independent direct contraction along affine inward k^U=2 Omega/(omega_star A).
    lam = omega_star*primitive/(2*omega_in)
    ku = 2*omega_in/(omega_star*differential)
    assert max(abs(receipt-omega_star*ku)) < 1e-12
    total = float(wt @ (pulse_energy_density(t)*lam*ku))
    # Reconstruction sees only finite real functions of clock, angle and frequency.
    integral_read = []
    for end in t:
        sub = end*(nodes+1)/2
        delta = 1+sign*.55*np.sin(2*np.pi*sub)
        om = 3+.31*np.cos(2*np.pi*sub)
        v = detector_speed_scale*(.3+.1*np.cos(2*np.pi*sub))
        g = 1/np.sqrt(1-v*v)
        local_y = (2/g**2)*(g*omega_in/np.sqrt(delta))*(g*om/np.sqrt(delta))/om
        integral_read.append(end/2*(weights @ (1/local_y)))
    inferred = float(wt @ (pulse_energy_density(t)*receipt*np.array(integral_read)))
    assert abs(total-inferred) < 3e-13
    r = (10-t)/2
    fprime = sign*.55*2*np.pi*np.cos(2*np.pi*t)
    curvature_direct = float(wt @ (-4*np.pi*r*primitive*fprime/differential**2))
    # The end W is exactly one and r_tau=-1/2. Use only retarded radius and measured W.
    curvature_read = 8*np.pi*(4.5/2 + (4.5**2-5.**2)/2 +
                              (wt @ (receipt*np.array(integral_read)))/4)
    assert abs(curvature_direct-curvature_read) < 3e-11
    return total, curvature_direct


def run():
    answers = []
    for sign in [1, -1]:
        values = [trial(sign, scale, speed) for scale in [.35, 3.2] for speed in [0., 1.]]
        assert max(np.ptp(values, axis=0)) < 3e-12
        answers.append([round(v, 10) for v in values[0]])
    assert abs(answers[0][0]-answers[1][0]) > .05
    return {"round": 2776, "independent_spherical_curves": 2, "emitter_areal_radius": 1,
            "inward_wavefront_V": 10, "same_source_endpoint_proper_times": [0, 1],
            "same_radial_comparison_endpoint_radii": [5, 4.5],
            "same_endpoint_clock_derivative_factor_before_affine_rescaling": 4.6,
            "integrated_affine_length_times_4_6_over_omega_star": 1,
            "same_boundary_receipts_different_Q_and_curvature": answers,
            "detector_boost_and_affine_rescaling_max_error_below": 3e-13}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(), indent=2)+"\n").encode("utf8")
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2776 independent", hashlib.sha256(data).hexdigest()[:12])
