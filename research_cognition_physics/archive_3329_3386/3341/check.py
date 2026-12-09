"""Rb dipole-exchange test. Use --check to compare against the frozen output."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spin(j):
    m = np.arange(-j, j + 1)
    plus = np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1)
    return [(plus + plus.T) / 2, (plus - plus.T) / (2j), np.diag(m)]


def couple(left, right):
    return [np.kron(a, np.eye(len(b))) + np.kron(np.eye(len(a)), b)
            for a, b in zip(left, right)]


def projector(angular, target, allowed):
    square = sum(a @ a for a in angular)
    unit = np.eye(len(square))
    p = unit
    for j in allowed:
        if j != target:
            p = p @ (square - j * (j + 1) * unit) / (target * (target + 1) - j * (j + 1))
    return p


def hyperfine(f, j, a, b=0):
    nuclear = 1.5
    k = f * (f + 1) - j * (j + 1) - nuclear * (nuclear + 1)
    dipole = a * k / 2
    if b == 0:
        return dipole
    return dipole + b * (0.75 * k * (k + 1) - nuclear * (nuclear + 1) * j * (j + 1)) / (
        2 * nuclear * (2 * nuclear - 1) * j * (2 * j - 1))


def spectrum(data, ground_f):
    orbital, electron, nuclear = spin(1), spin(0.5), spin(1.5)
    ground_total = couple(electron, nuclear)
    ground = projector(ground_total, ground_f, [1, 2])
    if ground_f == 1:
        m_zero = np.diag(np.isclose(np.diag(ground_total[2]), 0))
        ground = m_zero @ ground @ m_zero
    ground /= np.trace(ground)
    # Ground F=2 is rotationally averaged. F=1,m=0 sees transverse linear light.
    light = np.array([1, 0, -1]) / np.sqrt(2)
    excited_density = np.kron(np.outer(light, light), ground)
    fine = couple(orbital, electron)
    total = couple(fine, nuclear)
    lines = []
    for branch, j in enumerate([0.5, 1.5]):
        fine_selection = np.kron(projector(fine, j, [0.5, 1.5]), np.eye(4))
        for f in range(int(abs(1.5 - j)), int(1.5 + j) + 1):
            joint = fine_selection @ projector(total, f, [0, 1, 2, 3])
            weight = np.trace(joint @ excited_density).real
            if weight > 1e-10:
                offset = hyperfine(f, j, data['excited_A_MHz'][branch], data['excited_B_MHz'][branch])
                center = data['fine_centers_MHz'][branch] + offset - hyperfine(ground_f, 0.5, data['ground_A_MHz'])
                lines.append((branch, f, weight, center))
    assert np.isclose(sum(row[2] for row in lines), 1)
    return lines


def finite_field_lines(data, field):
    """Diagonalize each fine-structure manifold, retaining nuclear/electronic mixing."""
    orbit, electron, nucleus = spin(1), spin(0.5), spin(1.5)
    nuclear_g = data['nuclear_g_Bohr']
    zeeman = data['muB_over_h_MHz_G'] * field
    fg = couple(electron, nucleus)
    hg = sum(projector(fg, f, [1, 2]) * hyperfine(f, 0.5, data['ground_A_MHz'])
             for f in [1, 2])
    hg += zeeman * (data['electronic_g'][0] * np.kron(electron[2], np.eye(4)) +
                    nuclear_g * np.kron(np.eye(2), nucleus[2]))
    sector = np.flatnonzero(np.isclose(np.diag(fg[2]), 0))
    ground_energies, ground_vecs = np.linalg.eigh(hg[np.ix_(sector, sector)])
    ground = np.zeros(8, dtype=complex)
    ground[sector] = ground_vecs[:, 0]
    excited = np.kron(np.array([1, 0, -1]) / np.sqrt(2), ground)
    fine = couple(orbit, electron)
    total = couple(fine, nucleus)
    lines = []
    for branch, j in enumerate([0.5, 1.5]):
        p = np.kron(projector(fine, j, [0.5, 1.5]), np.eye(4))
        eig, vectors = np.linalg.eigh(p)
        basis = vectors[:, eig > 0.5]
        he = sum(projector(total, f, [0, 1, 2, 3]) *
                 hyperfine(f, j, data['excited_A_MHz'][branch], data['excited_B_MHz'][branch])
                 for f in range(int(abs(j - 1.5)), int(j + 1.5) + 1))
        he += zeeman * (data['electronic_g'][1 + branch] * np.kron(fine[2], np.eye(4)) +
                        nuclear_g * np.kron(np.eye(6), nucleus[2]))
        energies, modes = np.linalg.eigh(basis.conj().T @ he @ basis)
        strengths = abs((basis @ modes).conj().T @ excited) ** 2
        for i, (energy, weight) in enumerate(zip(energies, strengths)):
            if weight > 1e-14:
                center = data['fine_centers_MHz'][branch] + energy - ground_energies[0]
                lines.append((branch, i, weight, center))
    assert np.isclose(sum(row[2] for row in lines), 1.)
    return lines


def parts(lines, wavelength, data):
    light_freq = data['c'] * 1000 / wavelength
    coefficients = np.zeros(2)
    for branch, _, weight, center in lines:
        coefficients[branch] += weight * (1 / (center - light_freq) + 1 / (center + light_freq))
    coefficients *= data['hartree_over_h_MHz'] * data['D1_reduced_ea0'] ** 2 / 2
    coefficients[1] /= 2  # unit D2/D1 reduced strength ratio, relative to LS value 2
    return coefficients


def calculate(data):
    scalar, transverse = (spectrum(data, f) for f in (2, 1))
    tail = sum(data['tail_polarizability_au'])
    anchor, anchor_error = data['calibration_F2_scalar_nm']

    def fit(calibration, background, target_lines=transverse):
        a, b = parts(scalar, calibration, data)
        ratio = -(a + background) / b

        def alpha(wave):
            c1, c2 = parts(target_lines, wave, data)
            return c1 + ratio * c2 + background

        low, high = 789., 791.
        assert alpha(low) > 0 > alpha(high)
        for _ in range(54):
            mid = (low + high) / 2
            if alpha(mid) > 0:
                low = mid
            else:
                high = mid
        return (low + high) / 2, float(ratio), alpha

    zero, ratio, alpha = fit(anchor, tail)
    slope = (alpha(zero + 1e-5) - alpha(zero - 1e-5)) / 0.02
    observed, obs_error = data['holdout_F1_m0_transverse_nm']
    response = []
    for v in data['velocity_ms']:
        beta = v / data['c']
        doppler = np.sqrt((1 - beta) / (1 + beta))
        # For collinear motion through a paraxial mode, E'=D E.
        # For the transverse lab force dt'=dt/gamma, p_perp=p'_perp.
        gamma = 1 / np.sqrt(1 - beta ** 2)
        polar = alpha(zero / doppler) if v else 0.0
        impulse = (data['pulse_s'] * data['gradient_W_m3'] * polar * data['alpha_au_SI']
                   * doppler ** 2 / (2 * data['epsilon0'] * data['c'] * gamma))
        response.append(dict(velocity=v, zero_lab_nm=zero * doppler, rest_alpha_au=polar,
                             impulse_kg_m_s=impulse, impulse_in_photon_recoils=impulse * zero * 1e-9 / data['planck_Js']))
    sensitivities = {
        'F2_anchor_plus_1sd_pm': 1000 * (fit(anchor + anchor_error, tail)[0] - zero),
        'drop_entire_tail_and_refit_pm': 1000 * (fit(anchor, 0)[0] - zero),
        'tail_plus_0.12_au_and_refit_pm': 1000 * (fit(anchor, tail + 0.12)[0] - zero),
    }
    fields = [dict(B_G=field, zero_nm=fit(anchor, tail, finite_field_lines(data, field))[0])
              for field in data['field_scan_G']]
    assert abs(fields[0]['zero_nm'] - zero) < 1e-9
    return dict(F2_lines=scalar, F1_lines=transverse, inferred_strength_ratio=ratio, field_scan=fields,
                F1_predicted_nm=zero, F1_measured_minus_predicted_pm=1000 * (observed - zero),
                measured_sd_pm=1000 * obs_error, local_slope_au_per_pm=slope, sensitivities=sensitivities,
                common_tail_au=tail, signed_motion=response)


def check_tree(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(check_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(check_tree(x, y) for x, y in zip(a, b))
    return bool(np.isclose(a, b, rtol=2e-7, atol=1e-42 if abs(b) < 1e-15 else 2e-9))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate(json.loads((HERE / 'inputs.json').read_text(encoding='utf8')))
    file = HERE / 'results.json'
    if args.check:
        assert check_tree(result, json.loads(file.read_text(encoding='utf8')))
        print('3341 optical exchange check passed')
    else:
        file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
