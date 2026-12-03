"""Local three-leaf address analyzers and a color-independent conditional payment."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I3 = np.eye(3, dtype=complex)
I9 = np.eye(9)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def ket_projector(ket):
    return np.outer(ket, ket.conj())


def swap(i, j):
    matrix = I3.copy()
    matrix[[i, j]] = matrix[[j, i]]
    return matrix


def exchange(i, j, t):
    return math.cos(t) * I3 - 1j * math.sin(t) * swap(i, j)


def signed_phases(angles):
    # One-plus code: each Y_j is 2 |j><j| - I. Restore a harmless overall phase.
    angles = np.asarray(angles)
    pulses = I3.copy()
    for j, angle in enumerate(angles):
        generator = 2 * np.eye(3)[j] - 1
        pulses = pulses @ np.diag(np.exp(.5j * angle * generator))
    return np.exp(.5j * sum(angles)) * pulses


def native_fourier(target):
    reduced = target.copy()
    left_pulses = []
    angles = []
    for i, j, col in [(1, 2, 0), (0, 1, 0), (1, 2, 1)]:
        a, b = reduced[i, col], reduced[j, col]
        theta = math.atan2(abs(b), abs(a))
        input_angles = np.zeros(3)
        input_angles[[i, j]] = -np.angle([a, b])
        quarter = np.zeros(3)
        quarter[j] = math.pi / 2
        spectator = np.zeros(3)
        spectator[3-i-j] = theta
        rotation = (signed_phases(spectator-quarter) @ exchange(i, j, theta)
                    @ signed_phases(quarter+input_angles))
        reduced = rotation @ reduced
        left_pulses.append(rotation)
        angles.append(theta / math.pi)
        close(reduced[j, col], 0)
    diagonal = signed_phases(np.angle(np.diag(reduced)))
    close(reduced, diagonal)
    rebuilt = diagonal
    for pulse in reversed(left_pulses):
        rebuilt = pulse.conj().T @ rebuilt
    close(rebuilt, target)
    return rebuilt, angles


def match_effect(left, right):
    return sum(ket_projector(np.kron(u, v)) for u, v in zip(left.T, right.T))


def read(ket, effects):
    return np.array([np.vdot(ket, effect @ ket).real for effect in effects])


def rounded(x):
    if np.ndim(x):
        return [rounded(v) for v in x]
    return round(float(x) + 0., 10) or 0.


def calculate():
    source = json.loads((HERE / CFG["tree"]).read_text(encoding="utf-8"))
    receiver = json.loads((HERE / CFG["receiver"]).read_text(encoding="utf-8"))
    herald = source["local_count_outcomes"][str(CFG["source_count"])]["probability"]
    hit = Fraction(2, 9)
    assert abs(float(hit) - receiver["vacuum_xpair_ypair"][1]) < 1e-9
    close(herald, 3/8)
    # Reconstruct the three exchange amplitudes on both root-sign branches.
    phi = I3.ravel() / math.sqrt(3)
    for root in [0, 1]:
        conditional = np.zeros((3, 3), dtype=complex)
        for j in range(3):
            low = np.eye(3, dtype=int)[j]
            flips = np.count_nonzero(low != root)
            high = 1-low
            conditional[j, np.argmin(high)] = (-1j)**flips / math.sqrt(8)
        close(np.vdot(conditional, conditional).real, herald)
        close(ket_projector(conditional.ravel()/math.sqrt(herald)), ket_projector(phi))
    central = ket_projector(phi)
    omega = np.exp(2j*np.pi/3)
    x = np.arange(3)
    fourier, angles = native_fourier(omega**np.outer(x, x) / math.sqrt(3))
    bases = [I3] + [signed_phases((2*np.pi/3)*a*x*x) @ fourier for a in CFG["basis_chirps"]]
    effects = [match_effect(u, u.conj()) for u in bases]
    averaged = sum(effects)/4
    for i, u in enumerate(bases):
        close(u.conj().T @ u, I3)
        for v in bases[:i]:
            close(abs(u.conj().T @ v)**2, np.ones((3, 3))/3)
    close(averaged, (I9 + 3*central)/4)
    residuals = [m-central for m in effects]
    close([[np.trace(a@b) for a in residuals] for b in residuals], 2*np.eye(4))
    z = signed_phases(2*np.pi*x/3)
    shift = np.roll(I3, 1, axis=0)
    octets = [np.kron(I3, np.linalg.matrix_power(shift, a) @ np.linalg.matrix_power(z, b)) @ phi
              for a in range(3) for b in range(3) if a or b]
    close(sum(ket_projector(v) for v in octets)/8, (I9-central)/8)
    rotation = exchange(0, 1, np.pi*CFG["withheld_rotation_over_pi"])
    blind = np.kron(I3, rotation @ z @ rotation.conj().T) @ phi
    octet_by_setting = read(blind, effects)
    close(np.vdot(phi, blind), 0)
    close(sum(octet_by_setting), 1)
    diagonal = match_effect(I3, I3)/3
    calibration_miss = Fraction(CFG["calibration_miss_upper_per_setting"])
    # Two-address misrotation reaches the one-basis operator bound.
    theta = math.asin(math.sqrt(3*float(calibration_miss)/2))
    faulty = match_effect(I3, exchange(0, 1, theta))
    close(1-np.vdot(phi, faulty @ phi).real, float(calibration_miss))
    close(np.linalg.norm(faulty-effects[0], 2), math.sqrt(3*float(calibration_miss)/2))
    per_setting_trials = math.ceil(math.log(CFG["false_confidence_per_joint_audit"]/4)
                                   / math.log1p(-float(calibration_miss)))
    uniform = np.ones(3)/math.sqrt(3)
    control_product = np.kron(uniform, uniform)
    close(read(control_product, [averaged]), [0.5])
    conditional_click = [float(hit), float(hit)/4]
    return {
        "round": 2057,
        "one_specified_tree_orientation_rate": herald,
        "qr_exchange_angles_over_pi": rounded(angles),
        "accept_effect_eigenvalues": rounded(np.linalg.eigvalsh(averaged)),
        "pure_singlet_then_mixed_octet_acceptance": [1., .25],
        "local_equal_prior_error": .125,
        "blind_pure_octet_Z_rotated_one_half_exchange": rounded(octet_by_setting),
        "blind_mean_acceptance": rounded(octet_by_setting.mean()),
        "address_dephased_seed_acceptances": rounded([np.trace(diagonal@p).real for p in effects]),
        "wrong_same_complex_basis_seed_acceptances": rounded(read(phi, [match_effect(u, u) for u in bases])),
        "exchange_only_vs_target_uniform_product": [1/3, .5],
        "one_basis_bound_at_miss_budget": rounded(math.sin(theta)),
        "zero_misses_trials_per_setting_for_joint_audit": per_setting_trials,
        "target_hit_per_qualified_tree_pair_singlet_octet": rounded(conditional_click),
        "target_hit_per_ready_root_singlet_octet": rounded(np.array(conditional_click)*herald),
        "target_hit_blind_octet_by_setting": rounded(octet_by_setting*float(hit)),
        "mean_energy_received_per_qualified_pair_in_E0": rounded(np.array(conditional_click)*math.sqrt(2))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(calculate(), indent=2)+"\n").encode()
    stored = HERE/"results.json"
    if parser.parse_args().check:
        if stored.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit("Stored three-address results differ")
    else:
        stored.write_bytes(payload)
    print("2057 verified", hashlib.sha256(payload).hexdigest()[:12])
