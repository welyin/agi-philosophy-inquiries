"""Two local event samples, interleaved with a native dual-rail delivery."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
I = np.eye(2)
PAIR = np.array([0, 1, 1, 0], dtype=complex) / math.sqrt(2)


def evolve(angle):
    return np.diag(np.exp(-0.5j * angle * np.array([1., -1.])))


def send_cargo(state):
    # Axes label the two clock halves together, physical cargo rail and old partner.
    rails = np.zeros((4, 10, 2), dtype=complex)
    rails[:, :2, :] = state.reshape(4, 2, 2)
    for cell in range(4):
        for bit in range(2):
            left = 2*cell + bit
            right = 2*cell + 2 + (1-bit)
            old = rails[:, left, :].copy()
            rails[:, left, :] = -1j * rails[:, right, :]
            rails[:, right, :] = -1j * old
    assert np.count_nonzero(rails[:, :8, :]) == 0
    return rails.reshape(4, -1)


def read_clock(first, second, observable):
    cargo = np.array([0, 1, 1j, 0], dtype=complex) / math.sqrt(2)
    state = np.outer(np.kron(evolve(first), I) @ PAIR, cargo)
    probs = np.zeros((2, 2))
    for i, a in enumerate((1, -1)):
        start = np.kron((I+a*X)/2, I) @ state
        delivered = np.kron(I, evolve(second)) @ send_cargo(start)
        for j, b in enumerate((1, -1)):
            post = np.kron(I, (I+b*observable)/2) @ delivered
            probs[i, j] = np.vdot(post, post).real
            received = post.reshape(4, 10, 2)[:, 8:, :].reshape(4, 4)
            assert np.allclose(received.T @ received.conj(),
                               probs[i,j]*np.outer(cargo,cargo.conj()), atol=1e-13)
    assert np.allclose(probs.sum(axis=0), [0.5, 0.5])
    assert np.allclose(probs.sum(axis=1), [0.5, 0.5])
    return probs


def phase(gap, before, duration):
    tables = np.stack([read_clock(gap*before, gap*(before+duration), op) for op in (X, Y)])
    means = tables[:,0,0]+tables[:,1,1]-tables[:,0,1]-tables[:,1,0]
    z = complex(*means)
    assert abs(z-np.exp(1j*gap*duration)) < 5e-13
    return z, tables


def evaluate():
    gap = 2*SPEC["omega"]
    base = sum(SPEC["after_input_intervals"].values())
    pulses = SPEC["full_swaps"]*math.pi/(2*SPEC["omega"])
    center = pulses + SPEC["known_branch_center_in_addition_to_eight_pulses"]
    u = SPEC["quadrature_sampling_u"]
    delta = SPEC["failure_probability"]
    systematic = SPEC["phase_systematic_bound"]
    angle_error = math.asin(math.sqrt(2)*(u+systematic))
    width = SPEC["known_window_width"]
    assert gap*width/2 + angle_error < math.pi
    m = math.ceil(2*math.log(4/delta)/u**2)
    rng = np.random.default_rng(SPEC["seed"])
    trials = []
    branch_count = 0
    for wait in SPEC["hidden_waits"]:
        duration = base+wait
        assert abs(duration-center) <= width/2
        for before in SPEC["preparation_durations"]:
            z, observed = phase(gap, before, duration)
            branch_count += 8
        noisy = z*np.exp(1j*systematic/3)
        means = [2*rng.binomial(m, (1+v)/2)/m-1 for v in (noisy.real, noisy.imag)]
        principal = math.atan2(means[1], means[0])
        estimate = (principal+math.tau*round((gap*center-principal)/math.tau))/gap
        assert abs(estimate-duration) <= angle_error/gap
        _, gated = phase(gap, 1.7, duration-wait)
        _, no_wait = phase(gap, 1.7, base)
        _, aliased = phase(gap, before, duration+math.tau/gap)
        assert np.allclose(gated, no_wait, atol=1e-13)
        assert np.allclose(aliased, observed, atol=1e-13)
        trials.append({"inserted_wait":wait, "duration":round(duration,8),
                       "bilocal_parities":[round(z.real,8),round(z.imag,8)],
                       "finite_count_estimate":round(estimate,8)})
    return {"round":2724, "frequency_gap":gap, "spectator_checks_in_grid":branch_count,
            "pairs_per_quadrature":m, "pairs_in_one_delivery":2*m, "confidence":1-delta,
            "certified_time_error":round(angle_error/gap,8),
            "missing_wait_minimax_error":max(SPEC["hidden_waits"])/2,
            "time_alias_period":round(math.tau/gap,8), "held_out":trials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    raw = (json.dumps(evaluate(), ensure_ascii=False, indent=2)+"\n").encode()
    path = HERE / "results.json"
    if options.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2724 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
