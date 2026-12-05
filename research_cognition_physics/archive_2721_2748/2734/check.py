"""Finite physical time-bin echo, resonant pair and original-partner tests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def translated_train(envelope, delay):
    out = np.zeros(len(envelope) + 2, dtype=complex)
    out[delay:delay + len(envelope)] = envelope
    return out


def routed_isometry(pulse, envelope, orientation):
    # Rows are final material and actual arrival bin, columns are initial material.
    occ = np.array([0, 1, 0, 1])
    bins = len(envelope) + 2
    out = np.zeros((4, bins, 4), dtype=complex)
    for f in range(4):
        for i in range(4):
            delay = 1 + orientation * (occ[f] - occ[i])
            out[f, :, i] = pulse[f, i] * translated_train(envelope, delay)
    assert np.allclose(out.reshape(-1, 4).conj().T @ out.reshape(-1, 4), np.eye(4))
    return out


def merged_channel(v):
    return np.einsum("fti,gtj->fgij", v, v.conj())


def measure(v, rho):
    # A compatible actual joint outcome of final occupancy and arrival.
    joint = np.einsum("fti,ij,ftj->ft", v, rho, v.conj()).real
    assert joint.min() > -1e-12 and np.isclose(joint.sum(), 1)
    return joint.sum(axis=0) @ np.arange(v.shape[1]), joint[[1, 3], :].sum()


def bell_probability(v, u):
    # Ideal received single-excitation cargo and its original stationary partner.
    amplitude = np.einsum("fi,fti->t", u[1:3, 1:3].conj(), v[1:3, :, 1:3]) / 2
    return float(np.vdot(amplitude, amplitude).real)


def run():
    settings = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    q, r, a, phase = [settings[k] for k in ("q", "r", "swap_angle", "source_phase")]
    x = q*q-r*r
    rho = np.diag([1-2*q+x, q-x, q-x, x]).astype(complex)
    rho[1, 2] = r * np.exp(1j * phase)
    rho[2, 1] = rho[1, 2].conj()
    rows = []
    for m in settings["widths"]:
        j = np.arange(m)
        env = np.sqrt(2/(m+1))*np.sin(np.pi*(j+1)/(m+1))
        premean = np.abs(env)**2 @ j
        g = env[:-1] @ env[1:]
        topo = np.diag(np.ones(m-1)/2, 1) + np.diag(np.ones(m-1)/2, -1)
        assert np.isclose(g, np.linalg.eigvalsh(topo)[-1]) and np.isclose(g, np.cos(np.pi/(m+1)))
        sample = {}
        for chi in (0.0, np.pi/2):
            u = np.eye(4, dtype=complex)
            u[1:3, 1:3] = [[np.cos(a), -1j*np.sin(a)*np.exp(1j*chi)],
                             [-1j*np.sin(a)*np.exp(-1j*chi), np.cos(a)]]
            flow = (u @ rho @ u.conj().T)[[1, 3], [1, 3]].sum().real - q
            plus = routed_isometry(u, env, 1)
            minus = routed_isometry(u, env, -1)
            assert np.allclose(merged_channel(plus), merged_channel(minus))
            times = []
            for orientation, route in [(1, plus), (-1, minus)]:
                tm, pout = measure(route, rho)
                change = tm - premean - 1
                assert np.isclose(change, orientation*(pout-q))
                assert np.isclose(pout-q, flow*g)
                times.append(round(change, 10))
            prob = bell_probability(plus, u)
            wave = (np.cos(a)**2 * translated_train(env, 1)
                    + np.sin(a)**2 * (translated_train(env, 0) + translated_train(env, 2))/2)
            assert np.isclose(prob, np.vdot(wave, wave)) and np.isclose(prob, bell_probability(minus,u))
            sample["chi_0" if chi == 0 else "chi_pi_over_two"] = {
                "untapped_flux_in_gap_units":round(float(flow), 10),
                "actual_flux_in_gap_units":round(float(g*flow), 10),
                "opposite_echo_centroid_shifts_in_ticks":times,
                "partner_bell_probability":round(prob, 10)}
        rows.append({"occupied_incident_bins":m,"max_retained_coherent_response":round(float(g),10),
                     "tests":sample})
    return {"round":2734,"rows":rows,"action":"analytic finite circuits, no measured data"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    content = (json.dumps(run(), indent=2) + "\n").encode()
    path = Path(__file__).with_name("results.json")
    if args.check:
        assert path.read_bytes() == content
    else:
        path.write_bytes(content)
    print("2734 verified", hashlib.sha256(content).hexdigest()[:12])


if __name__ == "__main__":
    main()
