"""Coherent port reflections for a routed qubit and a live work register."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

I = np.eye(2)
X = I[::-1]
Z = np.diag([1., -1.])
Y = np.array([[0, -1j], [1j, 0]])
embed = np.eye(4, 2)
select = embed @ embed.T
flip_ready = 2*select-np.eye(4)
bell = np.array([1, 0, 0, 1.])/np.sqrt(2)


def rot(axis, angle):
    return np.cos(angle)*I-1j*np.sin(angle)*axis


def block(a, b):
    zero = np.zeros((2, 2))
    return np.block([[a, zero], [zero, b]])


def device(s, singular):
    # Two port transfers in a common *accessible* physical frame.
    lu, ru = rot(X, .74*s), rot(Z, -.53*s)
    c = np.diag(singular)
    b = np.diag(np.sqrt(1-np.array(singular)**2))
    mix = np.block([[c, -b], [b, c]])
    wq = block(rot(Y, s/9), rot(X, s/5))
    wp = wq @ block(lu, I) @ mix @ block(ru.conj().T, I)
    return wp, wq, lu, ru


def protocol(s, singular):
    wp, wq, lu, ru = device(s, singular)
    k = embed.T @ wq.conj().T @ wp @ embed
    r_p = wp @ flip_ready @ wp.conj().T
    r_q = wq @ flip_ready @ wq.conj().T
    finish = wq.conj().T @ r_p @ r_q @ wp @ embed
    np.testing.assert_allclose(finish[:2], 4*k @ k.conj().T @ k-3*k, atol=1e-13)
    values = np.array(singular)
    expected = abs(4*values**2-1)*np.sqrt(1-values**2)
    np.testing.assert_allclose(np.linalg.svd(finish[2:], compute_uv=False),
                               sorted(expected, reverse=True), atol=1e-13)
    polar = lu @ np.diag(np.where(values >= .9, 1., -1.)) @ ru.conj().T
    return k, finish, polar


def run():
    checks = 0
    for s in [0., .31, 1.1]:
        for spectra in ([.5, .5], [1., .5], [1., 1.]):
            _, out, target = protocol(s, spectra)
            np.testing.assert_allclose(out, embed @ target, atol=1e-13)
            np.testing.assert_allclose(np.kron(out, I) @ bell,
                                       np.kron(embed @ target, I) @ bell, atol=1e-13)
            checks += 1

    deviations = []
    for shift in [.001, .025, .07]:
        _, out, target = protocol(.81, [.5+shift, .5-shift])
        dev = np.linalg.norm(out-embed @ target, 2)
        deviations.append([shift, round(float(dev), 10)])
    # If the intermediate port is copied but its log is unreachable, the two
    # histories add as probabilities. Old-state dependent log is never removed.
    wp, wq, _, _ = device(0., [1., .5])
    p = wp @ embed
    reply = np.diag(p.conj().T @ select @ p).real
    tail = wq.conj().T @ (wp @ flip_ready @ wp.conj().T) @ flip_ready
    after_copy = [tail @ keep @ p for keep in (select, np.eye(4)-select)]
    good = sum(k[:2].conj().T @ k[:2] for k in after_copy)
    np.testing.assert_allclose(reply, [1., .25])
    np.testing.assert_allclose(good, np.diag([1, .625]), atol=1e-13)
    return dict(round=2683, exact_partner_checks=checks,
                sensitivity_angle_shift_and_operator_error=deviations,
                public_reply_input_zero_one=reply.tolist(),
                returned_after_public_copy=np.diag(good).real.round(10).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2683, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
