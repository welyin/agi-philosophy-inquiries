"""Six distinguishable trapped atoms. Exact triplet dynamics in a symmetric oscillator DVR."""
import argparse
from collections import Counter
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
HBAR = 6.62607015e-34 / (2 * math.pi)
MASS = {85: 84.91178974, 87: 86.90918053}
C6 = 5.4e-58
R0 = 6e-6


def triplet(n, zero_point, hw, c6_factor):
    oscillator = np.diag(np.sqrt(np.arange(1, n)), 1)
    pos, rotation = np.linalg.eigh(oscillator + oscillator.T)
    local_h = rotation.T @ (np.arange(n)[:, None] * rotation)
    radii = R0 + zero_point * pos
    assert radii.min() > 0
    potential = C6 * c6_factor / hw / (
        radii[:, None]**2 + radii[None, :]**2 + radii[:, None]*radii[None, :])**3
    # Particle labels are distinct. Initial state and Hamiltonian are permutation symmetric
    # within each triangle, allowing restriction to the normalized symmetric basis.
    basis = list(itertools.combinations_with_replacement(range(n), 3))
    lookup = {key: i for i, key in enumerate(basis)}
    h0 = np.zeros((len(basis), len(basis)))
    gs = np.zeros(len(basis))
    v = np.zeros(len(basis))
    for col, word in enumerate(basis):
        mult = Counter(word)
        perms = math.factorial(3) / math.prod(math.factorial(m) for m in mult.values())
        gs[col] = np.sqrt(perms) * np.prod(rotation[0, list(word)])
        v[col] = sum(potential[i,j] for i,j in itertools.combinations(word, 2))
        for src, count in mult.items():
            h0[col,col] += count * local_h[src,src]
            for dst in range(n):
                if dst == src:
                    continue
                other = list(word)
                other.remove(src)
                other.append(dst)
                row = lookup[tuple(sorted(other))]
                h0[row,col] += local_h[dst,src] * math.sqrt(count * (mult[dst] + 1))
    assert np.allclose(h0, h0.T) and np.linalg.norm(h0 @ gs) < 1e-11
    return h0, h0 + np.diag(v), gs


def evaluate(isotope, nu_khz, n, c6_factor=1):
    m = MASS[isotope] * 1.66053906892e-27
    omega = 2 * np.pi * nu_khz * 1000
    x0 = math.sqrt(HBAR/(2*m*omega))
    hw = HBAR * omega
    h0, hi, gs = triplet(n, x0, hw, c6_factor)
    e, u = np.linalg.eigh(hi)
    e0, u0 = np.linalg.eigh(h0)
    v = u.T @ gs
    force = 2 * C6 * c6_factor / (9 * R0**7)
    disp = force * x0 / hw
    snapshots = {}
    for periods in [0.25, 0.5, 1.0, 1.01]:
        angle = 2 * np.pi * periods
        active = u @ (np.exp(-1j * angle * e) * v)
        overlap = abs(np.vdot(gs, active))**2
        bare_prob = abs(u0.T @ active)**2
        echo = abs(np.dot(bare_prob, np.exp(-1j * angle * e0)))**2
        assert 0 <= overlap <= 1 + 1e-12 and 0 <= echo <= 1 + 1e-12
        if periods == 1:
            assert abs(echo - 1) < 1e-12
        snapshots[str(periods)] = dict(no_swap_contrast=overlap, swap_echo_contrast=echo,
                                       two_dwell_us=2000*periods/nu_khz,
                                       half_sum_Bell_fidelity=(1+overlap)/2)
    return dict(isotope=isotope, trap_kHz=nu_khz, Fock_states_each=n, C6_factor=c6_factor,
                triple_matrix_dimension=h0.shape[0], oscillator_rms_nm=x0*1e9,
                equilib_linear_excited_displacement_nm=force/(m*omega**2)*1e9,
                single_site_linear_displacement_coherent_units=disp, radial_force_N=force,
                linear_half_period_contrast=math.exp(-12*disp**2),
                minimum_single_atom_lifetime_us_for_half_survival_two_periods=6000/(nu_khz*math.log(2)),
                low_vibration_ring_matrix_element_fraction=abs(v[0])**2,
                lowest_symmetric_triplet_vibrational_spacing_hbar_omega=e[1]-e[0],
                times=snapshots)


def tidy(x):
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, int):
        return x
    return float(f"{x:.8g}")


def verify(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for key, value in actual.items():
            verify(value, stored[key])
    elif isinstance(actual, list):
        assert len(actual) == len(stored)
        for value, benchmark in zip(actual, stored):
            verify(value, benchmark)
    elif isinstance(actual, int):
        assert actual == stored
    else:
        np.testing.assert_allclose(actual, stored, rtol=2e-7, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = tidy({"85Rb": [evaluate(85, nu, 16) for nu in [35, 117]],
                 "cutoff_check": [evaluate(85, nu, 12) for nu in [35, 117]],
                 "87Rb_at_same_potential": [evaluate(87, nu, 16) for nu in [35, 117]],
                 "weak_trap_C6_sensitivity": [evaluate(85, 35, 16, s/5.4) for s in [4.4,6.4]]})
    p = HERE / "independent_results.json"
    if args.check:
        verify(data, json.loads(p.read_text(encoding="utf-8")))
        print("3239 independent: OK")
    else:
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
