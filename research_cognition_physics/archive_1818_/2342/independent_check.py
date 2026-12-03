"""Independent check of same-site orbital transport and return at n=3."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def projector(vector):
    return np.outer(vector, vector.conj())


def averaged_test(basis):
    pairs = [np.kron(v.conj(), v) for v in basis.T]
    return sum(projector(v) for v in pairs)


def calculate():
    source = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
    assert source['depth_in_recoil_energies'] == 54
    eye = np.eye(3)
    bright = np.ones(3) / math.sqrt(3)
    plus = projector(bright)
    minus = eye - plus
    omega = np.exp(2j * np.pi / 3)
    fourier = omega ** np.outer(np.arange(3), np.arange(3)) / math.sqrt(3)
    maximally_entangled = eye.reshape(9) / math.sqrt(3)
    phi = projector(maximally_entangled)
    zz, xx = averaged_test(eye), averaged_test(fourier)
    assert np.allclose(zz @ xx, phi)
    assert np.linalg.eigvalsh(np.eye(9) + phi - zz - xx).min() > -1e-12
    # Fixed-vector drive and arbitrary envelopes in the single-excitation window.
    drive = np.array([-3, 1, 5], dtype=float)
    hidden = np.cross(bright, drive)
    hidden /= np.linalg.norm(hidden)
    reflection = eye - 2 * projector(hidden)
    assert np.allclose(reflection @ drive, drive)
    assert np.allclose(reflection @ bright, bright)
    assert np.allclose(reflection @ plus, plus @ reflection)

    def transport(s_plus, s_minus, overlap, phase):
        polar = np.exp(-1j * phase)
        operators = [math.sqrt(s_plus) * polar * plus
                     + math.sqrt(s_minus) * overlap * minus,
                     math.sqrt(s_minus * (1 - overlap ** 2)) * minus]
        channel_state = sum(projector(np.kron(eye, k) @ maximally_entangled)
                            for k in operators)
        named = sum(np.abs(k[:, 0]) ** 2 for k in operators)
        joint = float(np.trace(phi @ channel_state).real)
        success = float(np.trace(channel_state).real)
        correct = [float(np.trace(test @ channel_state).real) for test in (zz, xx)]
        assert joint + 1e-12 >= sum(correct) - success
        assert np.allclose(named[1:],
                           (s_plus + s_minus - 2 * math.sqrt(s_plus * s_minus)
                            * overlap * math.cos(phase)) / 9)
        assert np.isclose(named[0], joint)
        return np.round([*named, success, joint, *correct], 10).tolist()

    return {
        'source': source['report'],
        'fixed_three_label_assembly_probability_if_uniform_given_n3': '1/120',
        'single_drive_visible_excited_dimension': int(np.linalg.matrix_rank(
            np.stack((plus @ drive, minus @ drive)))),
        'invisible_handoff_phase_partner_fidelity': round(abs(np.trace(reflection) / 3) ** 2, 10),
        'output_columns': ['p_return_named', 'p_other1', 'p_other2', 'success', 'F_ent_absolute',
                           'Z_basis_return_absolute', 'X_basis_return_absolute'],
        'ideal_half_beat': transport(1, 1, 1, np.pi),
        'full_sector_record_half_beat': transport(1, 1, 0, np.pi),
        'ideal_one_beat': transport(1, 1, 1, 2 * np.pi),
        'full_sector_record_one_beat': transport(1, 1, 0, 2 * np.pi),
        'illustrative_plus_minus_survivals': [0.81, 0.64],
        'unequal_loss_coherent_half': transport(.81, .64, 1, np.pi),
        'unequal_loss_sector_record_half': transport(.81, .64, 0, np.pi),
        'unequal_loss_coherent_one': transport(.81, .64, 1, 2 * np.pi),
        'unequal_loss_sector_record_one': transport(.81, .64, 0, 2 * np.pi),
        'two_basis_choi_bound_operator_eigenvalues':
            np.rint(np.linalg.eigvalsh(np.eye(9) + phi - zz - xx)).astype(int).tolist()
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    data = (json.dumps(calculate(), indent=2, allow_nan=False) + '\n').encode()
    target = HERE / 'independent_results.json'
    if parser.parse_args().check:
        assert data == target.read_bytes(), 'frozen independent result differs'
    else:
        with target.open('xb') as out:
            out.write(data)
    print('2342 independent', hashlib.sha256(data).hexdigest()[:12])
