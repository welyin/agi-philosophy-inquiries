"""Propagate native hard-core exchanges on five physical tracks with two routed addresses."""
import argparse
import json
from pathlib import Path
import numpy as np


def pulse(left, right, angle):
    unitary = np.eye(32, dtype=complex)
    for word in range(32):
        if ((word >> left) ^ (word >> right)) & 1:
            opposite = word ^ ((1 << left) | (1 << right))
            unitary[word, word] = np.cos(angle)
            unitary[opposite, word] = -1j * np.sin(angle)
    return unitary


def y_via(guard, t):
    s = pulse(0, guard, np.pi / 2)
    return s @ pulse(guard, 1, t) @ s.conj().T


def embed(slot, basis):
    idle = slot is None
    encoder = np.zeros((32 * 4, 4), complex)  # physical station, then addresses A and B
    for i in range(2):
        for j in range(2):
            bits = [i, j]
            column = 2*i+j
            if idle:
                word = 1 | (1 << 3)
                encoder[word * 4 + column, column] = 1
            else:
                loaded = bits[slot]
                bits[slot] = 0
                for out in range(2):
                    row = (1 << out) * 4 + 2*bits[0]+bits[1]
                    encoder[row, column] = basis[out, loaded]
    return encoder


def run(settings):
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]], complex)
    z = np.diag([1, -1])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    frames = {"X": (eye, x), "Y": (np.diag([1, -1j]), y), "Z": (h, z)}
    # 0=a, 1=b, 2=e, 3=b_left, 4=b_right.
    via = y_via(4, np.pi/4) @ y_via(3, -np.pi/4)
    move = pulse(1, 2, np.pi/2)
    park = move.conj().T @ via @ move
    parked = park[:, (1 | (1 << 3))]
    assert abs(abs(parked[(1 << 2) | (1 << 3)]) - 1) < 1e-14
    assert np.linalg.norm(park[:, [1, 2]] - np.eye(32)[:, [1, 2]]) < 1e-14
    # Independent use of five tracks for the fixed-angle detour:
    # 3=b_right and 4=a_right, BOTH empty; the right-block supply is held in e_right.
    transport = pulse(3, 4, np.pi/2) @ pulse(0, 3, np.pi/2)
    for t in [np.pi/4, -np.pi/4, np.pi/2, np.pi]:
        detour = transport.conj().T @ pulse(4, 1, -t) @ transport
        assert np.linalg.norm(detour[:, :8] - pulse(0, 1, t)[:, :8]) < 1e-13
    error = 0.
    unparked_error = 0.
    coherence_rows = []
    for t in settings:
        station = park.conj().T @ pulse(0, 1, t) @ park
        addressed = np.kron(station, np.eye(4))
        for frame, generator in frames.values():
            for slot in [None, 0, 1]:
                for sgn in ([1] if slot is None else [-1, 1]):
                    encoder = embed(slot, frame if sgn == 1 else z @ frame)
                    applied = addressed @ encoder
                    u = np.cos(t)*eye - 1j * sgn * np.sin(t)*generator
                    ideal = (np.eye(4) if slot is None else
                             (np.kron(u, eye) if slot == 0 else np.kron(eye, u)))
                    error = max(error, float(np.linalg.norm(applied - encoder @ ideal, 2)))
                    unparked_error = max(unparked_error, float(np.linalg.norm(
                        applied-encoder @ encoder.conj().T @ applied, 2)))
        active = embed(0, eye)
        q = np.array([1, 0, 0, 0])
        flag = (q + active.conj().T @ addressed @ active @ q) / 2
        plus = float(np.vdot(flag, flag).real)
        assert abs(plus - (1+np.cos(t))/2) < 1e-14
        coherence_rows.append(round(plus, 10))
    assert error < 1e-13 and unparked_error < 1e-13
    a = settings[0]
    u = np.cos(a)*eye - 1j*np.sin(a)*x
    v = np.cos(a+np.pi)*eye - 1j*np.sin(a+np.pi)*x
    assert np.linalg.norm(np.kron(u,u.conj()) - np.kron(v,v.conj())) < 1e-14
    return {"round": 2702, "angles": settings, "controlled_plus_probabilities": coherence_rows,
            "phase_witness_shifted_by_pi": round(float((1-np.cos(a))/2),10),
            "axes": list(frames), "selector_blocks_checked": 15 * len(settings),
            "max_full_isometry_error_below_1e-13": True,
            "max_station_return_error_below_1e-13": True,
            "channel_unchanged_by_pi_shift": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    folder = Path(__file__).resolve().parent
    report = run(json.loads((folder/"inputs.json").read_text(encoding="utf-8"))["angles"])
    target = folder/"results.json"
    if args.check:
        assert report == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("2702 native exchange and full-column checks passed")
