"""Explicit hard-core pair pulses for two conditional transfers and local feedback."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
C0, C1, S, A, B, V, F0, F1 = range(8)


def pulses_for_rotation(a, b, control, angle, on_occupied=True):
    via_control = -angle / 2 if on_occupied else angle / 2
    stream = []
    for mediator, theta in [(control, via_control), (V, angle / 2)]:
        stream.extend([(a, mediator, 1.5 * math.pi), (mediator, b, theta % math.tau),
                       (a, mediator, 0.5 * math.pi)])
    return stream


@lru_cache(None)
def hopping_pairs(size, a, b):
    left = np.array([k for k in range(size) if (k >> a) & 1 and not (k >> b) & 1])
    right = left ^ (1 << a) ^ (1 << b)
    return left, right


def advance(state, sequence):
    vector = state.copy()
    for a, b, theta in sequence:
        i, j = hopping_pairs(len(state), a, b)
        old_i, old_j = vector[i], vector[j]
        c, s = math.cos(theta), -1j * math.sin(theta)
        vector[i] = c * old_i + s * old_j
        vector[j] = c * old_j + s * old_i
    return vector


def codeword(label, hole):
    occupied = (1 << int(label)) + (1 << S) + (1 << A) + (1 << B)
    return occupied - (1 << {"S": S, "A": A, "B": B}[hole])


def real(value):
    result = round(float(value), 10)
    return result if result else 0.0


def measure_tag(sequence, shots, angle, start, cancel=False):
    wave = np.zeros(256, complex)
    wave[start + (1 << F0)] = 1
    wave = advance(wave, sequence)
    tag = pulses_for_rotation(F0, F1, C1, angle)
    wave = advance(wave, tag)
    if cancel:
        wave = advance(wave, pulses_for_rotation(F0, F1, C1, -angle))
    for _ in range(shots - 1):
        wave = advance(wave, sequence)
    detector_ids = [start + (1 << k) for k in (F0, F1)]
    return float(np.sum(abs(wave[detector_ids]) ** 2))


def calculate(cfg):
    rounds = cfg["return_after_cycles"]
    x, y = [math.acos(math.sqrt(2) * math.cos(k * math.pi / 7))
            for k in cfg["phase_targets_in_sevenths_of_pi"]]
    alpha, beta = x - y, x + y
    branch0 = pulses_for_rotation(S, A, C0, alpha)
    branch1 = pulses_for_rotation(B, S, C1, beta)
    record = pulses_for_rotation(C0, C1, S, math.pi / 2, on_occupied=False)
    schedule = branch0 + branch1 + record
    ids = [codeword(*pair) for pair in cfg["logical_basis"]]
    embedding = np.eye(64, dtype=complex)[:, ids]
    a, b = math.cos(alpha), math.cos(beta)
    u, v = math.sin(alpha), math.sin(beta)
    logical = np.eye(6)
    logical[:4, :4] = [[a,-u,0,0], [0,0,-b,v], [u,a,0,0], [0,0,v,b]]
    physical = advance(embedding, schedule)
    assert np.linalg.norm(physical - embedding @ logical) < 1.e-12
    eig_phases = np.sort(np.angle(np.linalg.eigvals(logical[:4, :4])) * 7 / math.pi)
    assert np.allclose(eig_phases, [-5,-1,1,5])
    half = embedding @ np.diag([-1,-1,-1,-1,1,1])
    measured = embedding.copy()
    for step in range(1, rounds + 1):
        measured = advance(measured, schedule)
        if step == 2:
            second = abs(measured[ids[3], 0]) ** 2
        if step == rounds // 2:
            assert np.linalg.norm(measured - half) < 1.e-12
    assert np.linalg.norm(measured - embedding) < 1.e-12
    # Columns carry six orthogonal states of an untouched external reference.
    assert np.linalg.norm((measured - embedding) / np.sqrt(6)) < 1.e-12
    no_record = advance(embedding, (branch0 + branch1) * 2)
    assert abs(no_record[ids[3], 0]) < 1.e-12 and abs(second - (u*v)**2) < 1.e-12
    tag_checks = []
    for angle_pi in cfg["tag_angle_in_pi"]:
        tag_angle = math.pi * angle_pi
        achieved = measure_tag(schedule, rounds, tag_angle, ids[0])
        expected = a**4 + u**4 + 2 * a*a*u*u*math.cos(tag_angle)
        assert abs(achieved - expected) < 1.e-12
        restored = measure_tag(schedule, rounds, tag_angle, ids[0], cancel=True)
        assert abs(restored - 1) < 1.e-12
        tag_checks.append([real(angle_pi), real(math.cos(tag_angle)), real(achieved), real(restored)])
    pulse_total = len(schedule) * rounds
    rotating_time = rounds * sum(theta for _, _, theta in schedule) / cfg["xy_rate"]
    assert math.isclose(rotating_time * cfg["xy_rate"] / math.pi, 231.)
    return {"rotation_angles_radians": [real(alpha),real(beta)],
            "transfer_probabilities_when_address_ready": [real(u*u),real(v*v)],
            "active_cycle_eigenphases_in_pi_over_seven": [real(z) for z in eig_phases],
            "occupied_coordinate_indices": ids, "pulse_count_cycle": len(schedule),
            "pulse_count_return": pulse_total, "active_time_for_return": real(rotating_time),
            "second_cycle_1_hole_B_hit": real(second), "same_without_feedback": 0.0,
            "seven_cycle_diagonal": [-1,-1,-1,-1,1,1], "complete_14_cycle_identity": True,
            "tag_angle_in_pi_overlap_return_cancelled_return": tag_checks,
            "miss_bound_from_only_angle_errors": real((pulse_total * cfg["per_pulse_angle_error"]) ** 2),
            "ordered_pulse_rails_and_positive_area_over_pi":
                [[int(i),int(j),real(z / math.pi)] for i,j,z in schedule]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    out = ROOT / "results.json"
    if args.write:
        with out.open("x", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(data,ensure_ascii=False,indent=2) + "\n")
    if json.loads(out.read_text(encoding="utf-8")) != data:
        raise SystemExit("2669 result discrepancy")
    print("2669 main",hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
