"""Two-fermion occupancy/spectroscopy and the three-site Hubbard holdout."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def orbital_hz(t, u, tilt=0., extra_triplet=0.):
    return np.array([[0., -2*t, 0., 0.], [-2*t, u, -2*tilt, 0.],
                     [0., -2*tilt, u, 0.], [0., 0., 0., extra_triplet]])


def rotate(h, seconds):
    freq, vec = np.linalg.eigh(h)
    return (vec * np.exp(-2j*np.pi*freq*seconds)) @ vec.T


def dimer(t, u):
    h = orbital_hz(t, u)
    e, v = np.linalg.eigh(h[:3,:3])
    p = float(np.sum(v[1:,0]**2))
    spread = float(e[2]-e[1])
    np.testing.assert_allclose([spread, p],
        [8*t*t / (np.hypot(u,4*t)+u), (1-u/np.hypot(u,4*t))/2])
    np.testing.assert_allclose(spread, 2*t*np.sqrt(p/(1-p)))
    return spread, p


def half_filled_chain(sites, t, u):
    n_up = (sites+1)//2
    n_down = sites-n_up
    basis = [sum(1 << i for i in a) + sum(1 << (sites + i) for i in b)
             for a in itertools.combinations(range(sites), n_up)
             for b in itertools.combinations(range(sites), n_down)]
    location = {k:i for i,k in enumerate(basis)}
    h = np.zeros((len(basis),len(basis)))
    double = []
    for col, state in enumerate(basis):
        num = sum(bool(state & (1<<i)) and bool(state & (1<<(sites+i))) for i in range(sites))
        double.append(num)
        h[col,col] = u*num
        for spin in range(2):
            for i in range(sites-1):
                a = spin*sites+i
                for dest, src in [(a,a+1),(a+1,a)]:
                    if not state & (1<<src) or state & (1<<dest):
                        continue
                    intermediate = state ^ (1<<src)
                    parity = (state & ((1<<src)-1)).bit_count() + (intermediate & ((1<<dest)-1)).bit_count()
                    final = intermediate ^ (1<<dest)
                    h[location[final], col] = -t*(-1)**parity
    np.testing.assert_allclose(h, h.T)
    e, v = np.linalg.eigh(h)
    return e, np.array(double) @ (v*v)


def rounded(x):
    return round(float(x), 8)


def run():
    # Supplement VIII: unmodulated tunnelling calibration, and zero-U modulation fit.
    raw, mod = 67.3, 70.7
    u = 10.1 * raw
    rows = {}
    for label, t in [('untuned',raw), ('zero_U_modulation_scale',mod)]:
        gap, p = dimer(t, u)
        pair, _ = half_filled_chain(2, t, u)
        chain, d = half_filled_chain(3, t, u)
        np.testing.assert_allclose(-pair[0], gap)
        np.testing.assert_allclose(chain[2], 0., atol=1e-11)
        actual = chain[1]-chain[0]
        rows[label] = dict(t_hz=t, balanced_orbital_gap_hz=rounded(gap),
                    ground_double_occupancy=rounded(p),
                    approx_4t2_over_U_hz=rounded(4*t*t/u),
                    three_site_low_levels_hz=list(map(rounded,chain[:3])),
                    three_site_doublon_weights=list(map(rounded,d[:3])),
                    three_site_doublet_splitting_hz=rounded(actual),
                    relative_error_of_copying_pair_gap=rounded((gap-actual)/actual))
    # A finite, time-dependent singlet-preserving preparation/spectroscopy probe.
    std = np.eye(4, dtype=complex)
    shifted = std.copy()
    for t, tilt, duration in [(raw,17.,.003),(mod,-22.,.007),(raw,0.,.011)]:
        std = rotate(orbital_hz(t,u,tilt),duration) @ std
        shifted = rotate(orbital_hz(t,u,tilt,extra_triplet=8.),duration) @ shifted
    np.testing.assert_allclose(std[:,:3], shifted[:,:3], atol=1e-12)
    gap, _ = dimer(raw,u)
    # In Ramsey comparison the extra f=8 Hz gives opposite signs at 1/(2f).
    nominal_quarter = 1/(4*gap)
    return dict(round=2333, material='Murmann et al., 6Li', fixed_U_over_h_Hz=rounded(u),
                source_scale_anchors_Hz=dict(bare=raw, modulation=mod, modulation_one_sigma=.3),
                rows=rows, spin_triplet_extra_Hz=8,
                actual_spin_gaps_with_same_orbital_spectra_Hz=list(map(rounded,[gap,gap+8])),
                Ramsey_opposite_ports_at_seconds=.0625, nominal_quarter_period_seconds=rounded(nominal_quarter),
                max_singlet_propagator_difference=rounded(np.linalg.norm((std-shifted)[:,:3])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    content = json.dumps(run(),ensure_ascii=False,indent=2)+'\n'
    output = HERE / 'independent_results.json'
    if args.check:
        assert output.read_text(encoding='utf-8') == content
    else:
        output.write_text(content, encoding='utf-8')
    print('2333 independent',hashlib.sha256(content.encode()).hexdigest()[:12])
