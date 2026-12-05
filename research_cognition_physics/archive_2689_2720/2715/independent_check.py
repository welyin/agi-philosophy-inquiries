"""Simulate actual named contrast, reference-word transport and public qubit records."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I = np.eye(2)
HAD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
PHASE = np.diag([1, 1j])


def axis(n):
    return np.tensordot(n, P, axes=1)


def angle(word, rho):
    return sum(amplitude * window * np.trace(observable @ rho).real for amplitude, window, observable in word)


def frame(word, u):
    return [(a, w, u @ o @ u.conj().T) for a, w, o in word]


def scale(word, t):
    return [(a, w * t, o) for a, w, o in word]


def address(word, reference, rho, bias):
    phase = angle(word + reference, rho)
    # The last beam splitter sends the two outcomes to named recipients.
    return HAD @ np.diag([np.exp(-1j*(phase+bias/2)), np.exp(1j*(phase+bias/2))]) @ HAD


def word_coordinates(word):
    return np.array([angle(word, (I + p)/2) for p in P])


def public_effect(word):
    result = np.zeros((2, 2), dtype=complex)
    for w, p in zip((0.5, 0.25, 0.25), P):
        h = angle(word, (I+p)/2)
        plus = (1 + np.sin(2*h))/2
        result += w*(plus*(I+p)/2 + (1-plus)*(I-p)/2)
    return result


def with_partner_state(route, cargo):
    dimension, partner = cargo.shape
    recipients = np.zeros((dimension + 1, dimension + 1, partner), dtype=complex)
    recipients[1:, 0, :] = route[0] * cargo
    recipients[0, 1:, :] = route[1] * cargo
    return recipients


def probe_error(word, probe):
    # h is learned only from legal Ramsey clicks. The unknown probe is actually measured.
    accepted = 0.
    old_partner = np.zeros((probe.shape[1], probe.shape[1]), dtype=complex)
    for w, observable in zip((0.5, 0.25, 0.25), P):
        cmp = (I+observable)/2
        probs = np.abs(address(word, [], cmp, -np.pi/2)[:, 0])**2
        for k, sign in enumerate((1, -1)):
            post = ((I+sign*observable)/2) @ probe
            for r, pr in enumerate(probs):
                coefficient = w*pr
                if k == r:
                    accepted += coefficient*np.linalg.norm(post)**2
                old_partner += coefficient*post.T @ post.conj()
    predicted = np.trace(probe.conj().T @ public_effect(word) @ probe).real
    return max(abs(accepted-predicted), np.max(np.abs(old_partner-probe.T @ probe.conj())))


def main():
    rng = np.random.default_rng(7842715)
    max_error = 0.
    for _ in range(96):
        def make_word():
            out = []
            for i in range(4):
                n = rng.normal(size=3)
                n /= np.linalg.norm(n)
                out.append((rng.uniform(-0.7, 0.7), rng.uniform(-1.1, 1.1), axis(n)))
            return out
        w, d, r = make_word(), make_word(), make_word()
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        g = q[0]*I + 1j*axis(q[1:])
        n = rng.normal(size=3)
        n /= max(1., np.linalg.norm(n))
        rho = (I + axis(n))/2
        phi = rng.uniform(-2, 2)
        cargo = rng.normal(size=(3, 5)) + 1j*rng.normal(size=(3, 5))
        cargo /= np.linalg.norm(cargo)
        # New word T_d R_g w. Test physically appends -d and R_g r, with a reoriented known question.
        original = address(w, r, rho, phi)
        moved = address(d+frame(w,g), scale(d,-1)+frame(r,g), g@rho@g.conj().T, phi)
        t = rng.uniform()
        mid = scale(w,1-t) + scale(d,t)
        moved_mid = scale(r+frame(w,g),1-t) + scale(r+frame(d,g),t)
        required_mid = r+frame(mid,g)
        ev = public_effect(scale(mid,0.1))
        tested_probe = rng.normal(size=(2,4)) + 1j*rng.normal(size=(2,4))
        tested_probe /= np.linalg.norm(tested_probe)
        max_error = max(max_error, probe_error(scale(mid,0.1), tested_probe))
        h = word_coordinates(scale(mid,0.1))
        vals = np.linalg.eigvalsh(ev)
        assert 0 <= vals[0] <= vals[-1] <= 1
        max_error = max(max_error, np.max(np.abs(moved-original)),
                        np.max(np.abs(with_partner_state(moved[:,0],cargo) - with_partner_state(original[:,0],cargo))),
                        np.max(np.abs(word_coordinates(moved_mid)-word_coordinates(required_mid))),
                        np.max(np.abs(ev - (I/2 + axis(np.array([0.5, 0.25, 0.25]) * np.sin(2*h))/2))),
                        np.max(np.abs(public_effect(scale(mid,-0.1)) - (I-ev))))
    assert max_error < 2e-12
    w = [(0.3, 1.0, P[0])]
    left = word_coordinates(frame(frame(w,PHASE),HAD))
    right = word_coordinates(frame(frame(w,HAD),PHASE))
    assert np.allclose(left, [0,-0.3,0]) and np.allclose(right,[0,0,0.3])
    d = np.array([0.36,0,0])
    z = np.array([0.36/np.sqrt(2),0.36/np.sqrt(2),0])
    triad = [float(np.sin(np.max(np.abs(v)))) for v in (d,z)]
    assert triad[0] > triad[1]
    # Fixed axes without continuous attenuation cannot distinguish a pi-shift on the first axis.
    alias = [(np.pi,1.,P[0])]
    old_alias_difference = 0.
    for p in P:
        a = (I+p)/2
        for bias in np.linspace(-1,1,11):
            old_alias_difference = max(old_alias_difference, abs(abs(address(alias,[],a,bias)[0,0])**2-abs(address([],[],a,bias)[0,0])**2))
    a = (I+P[0]/2)/2
    tuned_alias_difference = abs(abs(address(alias,[],a,0)[0,0])**2-abs(address([],[],a,0)[0,0])**2)
    assert old_alias_difference < 1e-14 and abs(tuned_alias_difference-1)<1e-14
    return {"round": 2715,"transport_tests_with_unknown_cargo_and_partner":96,
            "transport_covariance_and_public_reader_errors":"<2e-12",
            "original_same_anchor_distinct_words":["minus_Y","plus_Z"],
            "clipped_three_axis_norm_before_rotation":round(triad[0],12),
            "clipped_three_axis_norm_after_45_degrees":round(triad[1],12),
            "pi_alias_three_unattenuated_axes":"<1e-14",
            "same_alias_with_half_strength_X_reader":round(tuned_alias_difference,12)}


if __name__ == "__main__":
    value = json.dumps(main(), indent=2)+"\n"
    dest = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert dest.read_text(encoding="utf8")==value
    else:
        dest.write_text(value, encoding="utf8")
    print(hashlib.sha256(value.encode()).hexdigest()[:12])
