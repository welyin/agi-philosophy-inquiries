"""Ordered and folded intensities for the two long-short decay histories."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


TAU_S = 8.954e-11  # s, rounded reference numbers in the PDG listings
TAU_L = 5.116e-8
DM = 0.5293e10      # rad/s
L = TAU_S / TAU_L
G = (1 + L) / 2
W = DM * TAU_S


def integral(z, low, high):
    return (cmath.exp(high*z) - cmath.exp(low*z)) / z


def bin_response(low, high, c):
    long = integral(-L, low, high).real
    short = integral(-1, low, high).real
    interference = integral(complex(-G, W), low, high)
    even = long + short - 2*c*interference.real
    return even, ((long-short)/even, -2*interference.imag/even)


def asymmetry(row, d, s):
    return row[0]*d + row[1]*s


def direct_rate(t1, t2, theta):
    # Independent amplitude evaluation prior to integration over the earlier clock.
    ls = cmath.exp(-(.5*L+1j*W)*t1 - .5*t2 + .5j*theta)
    sl = cmath.exp(-.5*t1 - (.5*L+1j*W)*t2 - .5j*theta)
    return abs(ls-sl)**2


def rounded(x):
    if isinstance(x, dict):
        return {key: rounded(val) for key, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(val) for val in x]
    return round(x, 10) if isinstance(x, float) else x


def run():
    c, s = math.cos(.1), math.sin(.1)
    windows = [(1, 2), (4, 5), (7, 8)]
    rows = [bin_response(a, b, c)[1] for a, b in windows]
    nominal = [asymmetry(row, 0, s) for row in rows]
    # A population-only alternative, matched to the first signed bin.
    d_alt = nominal[0]/rows[0][0]
    assert c*c + d_alt*d_alt <= 1
    alt = [asymmetry(row, d_alt, 0) for row in rows]
    det = rows[0][0]*rows[1][1] - rows[0][1]*rows[1][0]
    d_rec = (nominal[0]*rows[1][1]-nominal[1]*rows[0][1])/det
    s_rec = (rows[0][0]*nominal[1]-rows[1][0]*nominal[0])/det
    norm_inverse = max(abs(rows[1][1])+abs(rows[0][1]),
                       abs(rows[1][0])+abs(rows[0][0]))/abs(det)
    assert abs(d_rec) < 2e-14 and abs(s_rec-s) < 2e-14
    assert abs(asymmetry(rows[2], d_rec, s_rec)-nominal[2]) < 2e-14
    for t1,t2 in [(0,.74),(1.75,.12),(5.2,4.17),(10.,.2)]:
        gap = t1-t2
        damp = math.exp(-(1+L)*min(t1,t2))
        even = math.exp(-L*abs(gap))+math.exp(-abs(gap))
        cross = 2*math.exp(-G*abs(gap))
        expected = damp*(even-cross*(c*math.cos(W*gap)+s*math.sin(W*gap)))
        assert abs(direct_rate(t1,t2,.1)-expected) < 2e-14
        assert abs(direct_rate(t1,t2,.1)-direct_rate(t2,t1,-.1)) < 2e-14
    return rounded({
        'inputs': {'tau_S_seconds': str(TAU_S), 'tau_L_seconds': str(TAU_L),
                   'delta_m_over_hbar_rad_s': DM, 'delta_m_tauS': W,
                   'illustrative_phase_rad': .1},
        'physical_disk_if_zeta_SL_below_0.030': {'max_d2_plus_s2':1-.97**2,
                    'max_radius':math.sqrt(1-.97**2), 'coherent_phase_max_abs_rad':math.acos(.97)},
        'fold_indistinguishable': {'c':c,'zeta_effective':1-c,'s_pure':s,
                                   'population_only_d_matching_first_bin':d_alt},
        'truth_level_ordered_windows': [
            {'abs_t_in_tauS':window,'population_and_phase_coefficients':r,
             'A_pure_phase':n,'A_conjugate':-n,'A_equal_mixture':0,
             'A_calibrated_population_competitor':a}
            for window,r,n,a in zip(windows,rows,nominal,alt)],
        'two_bin_determinant':det, 'inverse_infinity_norm':norm_inverse,
        'third_bin_pure_minus_population':nominal[2]-alt[2],
        'second_bin_equal_absolute_separation_half_width':abs(nominal[1]-alt[1])/2,
        'raw_sources':['https://doi.org/10.1007/JHEP04(2022)059',
                       'https://doi.org/10.1016/j.physletb.2014.01.026',
                       'https://pdg.lbl.gov/2014/tables/rpp2014-sum-mesons.pdf']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    payload = (json.dumps(run(), indent=2, sort_keys=True) + '\n').encode()
    target = Path(__file__).with_name('independent_results.json')
    if parser.parse_args().check:
        if target.read_bytes() != payload:
            raise SystemExit('archived results differ')
    else:
        target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
