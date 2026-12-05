"""Compare nonthermal marked-packet propagation, a dark flux calibrator and flat hidden transport."""
import argparse
import hashlib
import json
from math import acos, ceil, cos, log, pi, sqrt
from pathlib import Path

import numpy as np


def proj(v):
    return np.outer(v, v.conj())


def same(a, b):
    np.testing.assert_allclose(a, b, atol=5e-12, rtol=5e-12)


def evolve(h, v, time):
    energies, modes = np.linalg.eigh(h)
    return modes@(np.exp(-1j*time*energies)*(modes.conj().T@v))


def local(site, sign):
    return np.diag([1, 1, np.exp(2j*pi*site*sign/3)]).reshape(-1)/sqrt(3)


def hamiltonian(sign, gap=3.0, hop=1.0, flux=0.0, link=None):
    link = np.eye(9) if link is None else link
    forward = np.kron(np.roll(np.eye(3), 1, axis=0), link)*np.exp(1j*flux/3)
    h = -hop*(forward+forward.conj().T)
    for j in range(3):
        h[9*j:9*j+9, 9*j:9*j+9] -= gap*proj(local(j, sign))
    return h


def reduced(sign, gap, flux, tau):
    k = 2*pi*np.arange(3)/3
    u = np.sqrt([2/3, 1/3])
    waves = []
    spectrum = []
    for angle in k:
        block = -2*np.diag([cos(angle-flux/3), cos(angle+sign*2*pi/3-flux/3)]) - gap*proj(u)
        waves.append(evolve(block, u, tau))
        spectrum.extend(np.linalg.eigvalsh(block))
        spectrum.extend([-2*cos(angle-flux/3)]*7)
    rows = [np.linalg.norm(np.exp(1j*k*j)@waves/3)**2 for j in range(3)]
    return np.array(rows), np.sort(spectrum)


def site_counts(h, v, tau):
    state = evolve(h, np.kron(np.eye(3)[0], v), tau)
    return np.sum(abs(state.reshape(3, 9))**2, axis=1)


def taylor(gap, hop, sign):
    h = hamiltonian(sign, gap, hop)
    direction = np.kron(np.diag([0, 1, -1]), np.eye(9))
    amplitudes = [np.kron(np.eye(3)[0], local(0, sign))]
    for order in range(1, 7):
        amplitudes.append((-1j/order)*(h@amplitudes[-1]))
    coefficients = [sum(np.vdot(amplitudes[i], direction@amplitudes[m-i]) for i in range(m+1))
                    for m in range(7)]
    target = -sign*(gap**2)*(hop**3)/(18*sqrt(3))
    same(coefficients, [0, 0, 0, 0, 0, target, 0])
    return target


def calculate():
    cfg = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    assert cfg["hopping_energy"] == 1 and cfg["bond_gap"] == 3 and cfg["external_loop_phase"] == 0
    u = local(0, 1)
    dark = np.roll(np.eye(3), 1, axis=0).reshape(-1)/sqrt(3)
    for s in [1,-1]:
        for j in range(3):
            same(np.vdot(dark, local(j, s)), 0)
        for gap, hop in [(3., 1.), (.7, 1.3)]:
            taylor(gap, hop, s)
        for flux in [0., .137, -.31]:
            h = hamiltonian(s, flux=flux)
            row, eig = reduced(s, 3., flux, 2.)
            same(np.linalg.eigvalsh(h), eig)
            same(site_counts(h, u, 2.), row)
            dark_energies = -2*np.cos(2*pi*np.arange(3)/3-flux/3)
            same(min(dark_energies), -2*cos(flux/3))
    observations = {}
    direct = hamiltonian(1)
    mirror = hamiltonian(-1)
    for tau in [1., 2., 3.]:
        row = site_counts(direct, u, tau)
        same(site_counts(mirror, u, tau), row[[0, 2, 1]])
        observations[str(int(tau))] = [round(float(p), 10) for p in row]
    link = np.eye(9, dtype=complex)
    link[-1, -1] = np.exp(4j*pi/3)
    hidden = hamiltonian(1, link=link)
    gauge = np.zeros((27, 27), complex)
    for j in range(3):
        gauge[9*j:9*j+9, 9*j:9*j+9] = np.linalg.matrix_power(link, j)
    same(np.linalg.matrix_power(link, 3), np.eye(9))
    same(hidden, gauge@mirror@gauge.conj().T)
    same(np.linalg.eigvalsh(hidden), np.linalg.eigvalsh(direct))
    same(site_counts(hidden, dark, 2.), site_counts(direct, dark, 2.))
    same(site_counts(hidden, u, 2.), site_counts(mirror, u, 2.))
    local_filter = (np.eye(9)+3*proj(u))/4
    matched = np.vdot(u, local_filter@u).real
    mismatch = np.vdot(link@u, local_filter@(link@u)).real
    same([matched, mismatch], [1., .5])
    deviation = abs(observations["2"][1]-observations["2"][2])
    eta = .001
    tolerance = 8*sqrt(eta)
    return {"time_in_hbar_per_hopping": observations,
            "power_5_direction_coefficient_in_T_over_hbar": round(taylor(3, 1, 1), 10),
            "dark_low_edge_over_hop_residual_allowed": eta,
            "maximum_abs_common_flux_radians": round(3*acos(1-eta/2), 10),
            "maximum_change_of_direction_at_time_2": round(tolerance, 10),
            "minimum_abs_direction_at_time_2_with_flux_uncertainty": round(deviation-tolerance, 10),
            "independent_complete_inputs_for_one_sided_one_percent_false_sign_bound":
                ceil(2*log(100)/(deviation-tolerance)**2),
            "old_four_basis_single_edge_calibrator": [1, .5]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    raw = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    out = Path(__file__).with_name("independent_results.json")
    if options.check:
        if raw != out.read_bytes():
            raise SystemExit("stored position probabilities differ")
    else:
        out.write_bytes(raw)
    print("2078 dark and marked packet propagation", hashlib.sha256(raw).hexdigest()[:12])
