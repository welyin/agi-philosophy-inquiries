"""3268: neutral pion residue, real-photon kinematics and free proton holdouts."""
import argparse
import json
from math import cos, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
I2, I4 = np.eye(2), np.eye(4)
ZERO = np.zeros((2, 2))
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
G0 = np.diag([1., 1., -1., -1.])
GS = np.array([np.block([[ZERO, s], [-s, ZERO]]) for s in PAULI])
G5 = 1j * G0 @ GS[0] @ GS[1] @ GS[2]


def slash(p):
    return G0 * p[0] - np.einsum('i,ijk->jk', p[1:], GS)


def vertex(e, q, kappa, mass):
    se, sq = slash(e), slash(q)
    return se - kappa * (se @ sq - sq @ se) / (4 * mass)


def amplitudes(w, angle, mass, mpi, product, alpha, kappa):
    theta = radians(angle)
    wp = w / (1 + w * (1 - cos(theta)) / mass)
    x = 2 * w * wp * (1 - cos(theta))
    p = np.array([mass, 0, 0, 0])
    k = w * np.array([1, 0, 0, 1])
    kp = wp * np.array([1, sin(theta), 0, cos(theta)])
    pp = p + k - kp
    spinor = sqrt(2 * mass) * np.vstack([I2, ZERO])
    lower = np.einsum('i,ijk->jk', pp[1:], PAULI) / (pp[0] + mass)
    bar = (sqrt(pp[0] + mass) * np.vstack([I2, lower])).conj().T @ G0
    ins = [np.array([0, 1, 0, 0]), np.array([0, 0, 1, 0])]
    outs = [np.array([0, cos(theta), 0, -sin(theta)]), ins[1]]
    positive = (slash(p + k) + mass * I4) / (2 * mass * w)
    crossed = (slash(p - kp) + mass * I4) / (-2 * mass * wp)

    def pair(ei, eo):
        vi, vo = vertex(ei, k, kappa, mass), vertex(eo, -kp, kappa, mass)
        born = -4*pi*alpha * bar @ (vo @ positive @ vi + vi @ crossed @ vo) @ spinor
        determinant = np.linalg.det(np.stack([k, ei, kp, eo]))
        pole = -product * determinant * (bar @ (1j*G5) @ spinor) / (mpi**2 + x)
        return born, pole

    for first, second in [(k, outs[0]), (ins[0], kp)]:
        for part in pair(first, second):
            assert np.linalg.norm(part) < 1e-11
    b, a = zip(*(pair(ei, eo) for ei in ins for eo in outs))
    return np.array(b), np.array(a), wp, x


def power(matrix):
    return float(np.vdot(matrix, matrix).real) / 4  # incident spin and polarization


def run(d):
    assert d["width_eV_stat_sys"] == json.loads((BASE.parent / '../archive_3143_3194/3186' / 'inputs.json').read_text(
        encoding='utf8'))['primex_gamma_gamma_eV']
    width, wstat, wsys = d['width_eV_stat_sys']
    gsq, gstat, gsys = d['pion_elastic_g2_over_4pi_stat_sys']
    m = d['masses_GeV']
    alpha, kappa = 1 / d['alpha_inverse'], d['proton_anomalous_moment']
    g = sqrt(4 * pi * gsq)
    fg = sqrt(64 * pi * width * 1e-9 / m['pi0']**3)
    product = g * fg
    conv = d['hbar_c_GeV_fm']
    errors = [0.5 * hypot(wstat / width, gstat / gsq),
              0.5 * hypot(wsys / width, gsys / gsq)]
    pure = {n: sign * product * 1e4 * conv**4 / (2*pi*m[n]*m['pi0']**2)
            for n, sign in [('p', -1), ('n', 1)]}
    factor = (1 - (m['pi0'] / d['monopole_matching_scale_GeV'])**2)**2
    non_p, non_n, _ = d['LN_table_I_non_pion_rounded_p_n_model_error']
    total = {'p': factor*pure['p'] + non_p, 'n': factor*pure['n'] + non_n}
    w = 1e-6
    born, pole, _, _ = amplitudes(w, 180, m['p'], m['pi0'], product, alpha, kappa)
    reduced = pole[1, 0, 0] / (-1j * w**3 * 8*pi*m['p']) * conv**4 * 1e4
    assert abs(reduced / pure['p'] - 1) < 1e-5
    assert abs(born[3, 0, 0].real + 8*pi*alpha) < 1e-8  # Thomson amplitude
    nb_conv = conv**2 * 1e7   # 1 fm² = 1e7 nb
    flux = nb_conv / (64*pi**2*m['p']**2)
    x_max = 4*(d['SAL_tagged_max_energy_MeV'] / 1000)**2
    # Loose upper bound across tagged bin/any physical angle, omitting recoil suppression.
    upper = flux * product**2 * x_max**3 / (4*(m['pi0']**2+x_max)**2)
    table = []
    for energy, d135, s135, d90, s90 in d['SAL_tagged_table_III_MeV_135_err_90_err']:
        for angle, obs, stat in [(135, d135, s135), (90, d90, s90)]:
            w = energy / 1000
            b, a, wp, x = amplitudes(w, angle, m['p'], m['pi0'], product, alpha, kappa)
            assert np.isclose(power(a), product**2*x**3/(4*(m['pi0']**2+x)**2), rtol=1e-12)
            lab = flux * (wp/w)**2
            # Independent textbook recoil limit: vanishing Pauli and pion terms.
            dirac, _, _, _ = amplitudes(w, angle, m['p'], m['pi0'], 0, alpha, 0)
            klein_nishina = (alpha/m['p'])**2/2 * (wp/w)**2 * (
                wp/w + w/wp - sin(radians(angle))**2) * nb_conv
            assert abs(lab * power(dirac) - klein_nishina) < 1e-10
            high_factor = ((gsq+gstat+gsys)/gsq) * ((width+wstat+wsys)/width)
            low_data = obs * (1-d['SAL_max_tagged_sys_frac']) - stat
            rest_bound = max(sqrt(low_data) - sqrt(upper*high_factor), 0)**2
            table.append(dict(energy_MeV=energy, angle_deg=angle, observed=obs,
                              stat=stat, born=lab*power(b), pion=lab*power(a),
                              born_plus_signed_pion=lab*power(b+a),
                              born_plus_reversed_pion=lab*power(b-a),
                              other_than_pion_norm2_window_bound_nb_sr=rest_bound))
    return dict(g_piNN=g, abs_F_pi_gamma_gamma_per_GeV=fg, residue_per_GeV=product,
                gamma_pion_in_1e_minus4_fm4=pure, relative_stat_sys=errors,
                conditional_error_p_stat_sys=[abs(pure['p'])*x for x in errors],
                LN_monopole_product_at_zero=factor, matched_totals_p_n=total,
                nominal_tag_range_pion_upper_nb_sr=upper, free_proton_table_nb_sr=table)


def close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            close(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            close(x, y)
    else:
        np.testing.assert_allclose(a, b, rtol=3e-11, atol=2e-12)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    flag = cli.parse_args().check
    result = run(json.loads((BASE/'inputs.json').read_text(encoding='utf8')))
    file = BASE/'results.json'
    if flag:
        close(result, json.loads(file.read_text(encoding='utf8')))
        print('3268 main OK')
    else:
        file.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
