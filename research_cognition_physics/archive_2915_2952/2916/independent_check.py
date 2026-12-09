"""Independent linearized-Riemann and joint Ramsey checks for round 2916."""
import argparse
import json
from math import cos, pi, sin
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H0, OMEGA, PHASE, ELL = .005, .2, .37, 1.
LAMBDA = 2.
PERIOD = 2 * pi / OMEGA
METRIC = np.diag([-1., 1., 1., 1.])
POLARIZATION = np.diag([0., 1., -1., 0.])
BELL = np.array([1., 0., 0., 1.], dtype=complex) / np.sqrt(2.)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def linear_tides(direction, amplitude, frequency):
    """Curvature amplitude before cos(phase), obtained from all metric Hessian entries."""
    wave = frequency * np.array([1., 0., 0., -direction])
    hess = -H0 * amplitude * np.einsum("ab,c,d->abcd", POLARIZATION, wave, wave)
    r = .5 * (hess.transpose(0, 2, 3, 1) + hess.transpose(2, 0, 1, 3)
              - hess.transpose(2, 0, 3, 1) - hess.transpose(0, 2, 1, 3))
    # R_abcd = (h_ad,bc + h_bc,ad - h_bd,ac - h_ac,bd)/2.
    assert np.max(np.abs(np.einsum("ac,abcd->bd", METRIC, r))) < 1e-16
    assert np.allclose(r, -r.swapaxes(0, 1), rtol=0., atol=1e-16)
    electric = r[1:, 0, 1:, 0]
    magnetic = np.stack([r[a, b, 1:, 0] for a, b in ((2, 3), (3, 1), (1, 2))])
    assert np.allclose(magnetic, magnetic.T) and np.allclose(electric, electric.T)
    return electric, magnetic


def integrals(beams, start=0., stop=PERIOD, frequency=OMEGA):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    half = (stop - start) / 2
    times = half * nodes + start + half
    dt = half * weights
    de, db, ddb = (np.zeros((len(times), 3, 3)) for _ in range(3))
    for direction, strength, offset in beams:
        e, b = linear_tides(direction, strength, frequency)
        angle = frequency * times + PHASE + offset
        envelope = np.cos(angle)[:, None, None]
        de += envelope * e
        db += envelope * b
        ddb -= frequency * np.sin(angle)[:, None, None] * b
    return np.array([ELL ** n * np.einsum("i,ijk,ijk->", dt, v, v)
                     for n, v in ((3, de), (3, db), (5, ddb))])


def ramsey(phase):
    # Cargo qubit is first; partner is left untouched.
    gate = np.kron(np.diag([1., np.exp(-1j * phase)]), np.eye(2))
    state = (gate @ BELL).reshape(2, 2)
    partner = state.conj().T @ state
    assert np.max(np.abs(partner - np.eye(2) / 2)) < 5e-16
    signed = -np.vdot(state.ravel(), np.kron(Y, X) @ state.ravel()).real
    assert abs(signed - np.sin(phase)) < 2e-18
    return (1 + signed) / 2


def run():
    forward = [(1, 1., 0.)]
    electric = forward + [(-1, 1., 0.)]
    magnetic = forward + [(-1, -1., 0.)]
    pair = forward + [(-1, .5, pi / 3)]
    single, e, b, mix = (integrals(beams) for beams in (forward, electric, magnetic, pair))
    unit = pi * 1e-7
    np.testing.assert_allclose([single[:2], e[:2], b[:2], mix[:2]],
                               unit * np.array([[1, 1], [4, 0], [0, 4], [1.75, .75]]),
                               atol=2e-20, rtol=2e-13)
    rows = []
    for mu in (.5, 1.5):
        response = np.array([LAMBDA, mu, 0.])
        calibrations = [float(e @ response), float(b @ response)]
        one = float(single @ response)
        assert abs(one - sum(calibrations) / 4) < 1e-20
        rows.append({"delta_lambda_B": mu, "same_node_calibration_phases": calibrations,
                     "one_beam_joint_probability": ramsey(one),
                     "unequal_beams_phase": float(mix @ response)})
    # Additional held-out protocol: nonintegral window and a new source phase.
    start, stop, ratio, delta = .31 / OMEGA, 2.81 / OMEGA, .41, .57
    fresh = integrals(forward + [(-1, ratio, delta)], start, stop)
    initial, final = OMEGA * start + PHASE, OMEGA * stop + PHASE

    def cross(a, b):
        return ((final - initial) * cos(a - b) / 2
                + (sin(2 * final + a + b) - sin(2 * initial + a + b)) / 4)

    c0 = ELL**3 * H0**2 * OMEGA**3 / 2
    auto = cross(0., 0.) + ratio**2 * cross(delta, delta)
    beat = 2 * ratio * cross(0., delta)
    known_moments = c0 * np.array([auto + beat, auto - beat])
    fitted = np.linalg.solve(np.array([e[:2], b[:2]]), rows[0]["same_node_calibration_phases"])
    predicted = float(known_moments @ fitted)
    np.testing.assert_allclose(fresh[:2], known_moments, rtol=3e-13, atol=1e-20)
    assert abs(fresh[:2] @ np.array([2., .5]) - predicted) < 1e-20

    # New dispersive term and compensating static shift agree only on full-period
    # monochromatic calibrations; changing the frequency probes the freedom.
    nu = .7
    compensation = np.array([0., -nu * (OMEGA * ELL)**2, nu])
    for weights in (single, e, b, mix):
        assert abs(weights @ compensation) < 1e-20
    higher = integrals(forward, stop=PERIOD/2, frequency=2 * OMEGA)
    gap = float(higher @ compensation)
    expected = nu * ELL**2 * (4 - 1) * OMEGA**2 * higher[1]
    assert abs(gap - expected) < 1e-20 and gap > 1e-8
    return {"full_period_1beam_electric_weight": float(single[0]),
            "calibrations_and_holdouts": rows,
            "short_window_two_beams": {"time_in_wave_radians": [.31, 2.81],
                                       "reverse_amplitude": ratio, "extra_phase": delta,
                                       "predicted_phase": predicted,
                                       "joint_probability": ramsey(predicted)},
            "double_frequency_extra_phase_nu_0p7": gap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    path = HERE / "independent_results.json"
    if check:
        def compare(new, archived):
            if isinstance(new, dict):
                assert new.keys() == archived.keys()
                for key in new:
                    compare(new[key], archived[key])
            elif isinstance(new, list):
                assert len(new) == len(archived)
                for a, b in zip(new, archived):
                    compare(a, b)
            else:
                np.testing.assert_allclose(new, archived, rtol=2e-12, atol=1e-20)
        compare(result, json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
