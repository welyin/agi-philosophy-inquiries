"""Recover a net-heat instrument by energy differences; test the old gate and its limits."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def choi(operators):
    # Input first, output second; unnormalized input Bell vector.
    vecs = [op.T.reshape(-1) for op in operators]
    return sum(np.outer(v, v.conj()) for v in vecs)


def split_energy(joint, incoming, outgoing):
    labels = (np.array(incoming)[:, None] - np.array(outgoing)).ravel()
    return {int(q): joint*np.outer(labels == q, labels == q) for q in np.unique(labels)}


def failed_gate(data):
    old = json.loads((HERE/data["previous_gate"]).read_text(encoding="utf8"))
    hist = json.loads((HERE/data["frozen_holdouts"]).read_text(encoding="utf8"))["normal"]
    hs = data["bath_energies_in_gaps"]
    start, levels = old["weight_start"], old["weight_levels"]
    full = []
    for flip in (False, True):
        branches = {q: [] for q in range(-2, 3)}
        for r, numer in enumerate(old["bath_probabilities_over_16"]):
            for e in old["phase_ticket_labels"]:
                q = hs[e] - hs[r]
                alt = bool(e) ^ flip
                business = np.diag([1, -1 if alt else 1])
                k = np.zeros((levels*2, 2))
                balance = start-q
                k[2*balance:2*balance+2] = np.sqrt(numer/32)*business
                branches[q].append(k)
        actual = {q: choi(ks) for q, ks in branches.items()}
        j = sum(actual.values())
        from_process = split_energy(j, [start, start], np.repeat(np.arange(levels), 2))
        for q in actual:
            np.testing.assert_allclose(from_process[q], actual[q], atol=1e-14)
        # Ignore the energy coordinate in each subchannel, keep its logical Choi state.
        logical = [np.trace(v.reshape(2, levels, 2, 2, levels, 2), axis1=1, axis2=4)
                   .reshape(4, 4)/2 for v in actual.values()]
        full.append(logical)
    parity = np.kron([[0, 1], [1, 0]], [[0, 1], [1, 0]])
    prob = np.array([np.trace(x) for x in full[0]])
    signed = np.array([np.trace(parity @ x) for x in full[0]])
    for got, key in ((prob, "conditional_failure_heat"), (signed, "conditional_failure_signed_XXXX_by_heat")):
        np.testing.assert_allclose(got, [float(Fraction(x)) for x in hist[key]])
    np.testing.assert_allclose(sum(full[0]), sum(full[1]), atol=1e-14)
    np.testing.assert_allclose(prob, [np.trace(x) for x in full[1]])
    distance = sum(np.linalg.norm(x-y, ord="nuc") for x, y in zip(*full))/2
    assert np.isclose(distance, 15/16)
    return {"q":list(range(-2, 3)), "q_probability":prob.tolist(),
            "original_partner_signed_by_q":signed.tolist(), "thermal_channel_distance":float(distance)}


def coherent_same_drop(pe):
    # Energy-conserving swaps |j,0> <-> |j-1,1> in each nontrivial shell.
    unitary = np.eye(6)[[0, 2, 1, 4, 3, 5]]
    en = np.diag([0, 1, 1, 2, 2, 3])
    np.testing.assert_allclose(unitary @ en, en @ unitary)
    ks = [(hf-hi, np.sqrt([1-pe, pe][hi])*unitary[hf::2, hi::2])
          for hi, hf in itertools.product(range(2), repeat=2)]
    j = choi([k for _, k in ks])
    inferred = split_energy(j, range(3), range(3))
    for q in (-1, 0, 1):
        np.testing.assert_allclose(inferred[q], choi([k for v, k in ks if v == q]))
    ref = np.eye(2)
    source = np.eye(6)[[1, 5]].sum(axis=0)/np.sqrt(2)
    ideal = np.eye(6)[[0, 4]].sum(axis=0)/np.sqrt(2)
    down = next(k for q, k in ks if q == 1)
    coherent = np.kron(ref, down) @ source
    tapped = [np.kron(ref, down @ np.diag(np.eye(3)[n])) @ source for n in range(3)]
    p = np.vdot(coherent, coherent).real
    plain = abs(ideal @ coherent)**2/p
    monitored = sum(abs(ideal @ x)**2 for x in tapped)/p
    np.testing.assert_allclose([p, plain, monitored], [1-pe, 1, .5])
    return {"one_gap_probability":float(p), "partner_given_drop":float(plain),
            "partner_after_resolving_initial_level":float(monitored)}


def two_sites(data):
    result = []
    pairs = list(itertools.product(data["transfers_per_site"], repeat=2))
    for a, b in data["gap_ratios_A_B_in_ticks"]:
        groups = {}
        for i,j in pairs:
            groups.setdefault(i*a+j*b, []).append((i,j))
        keys = sorted(groups)
        separates = all(len(v) == 1 for v in groups.values())
        result.append({"gaps_in_ticks":[a,b], "distinct_balances":len(groups),
                       "max_multiplicity":max(map(len,groups.values())),
                       "weight_levels_if_uniform_step_one_tick":keys[-1]-keys[0]+1,
                       "max_error_exclusive_in_A_gaps":min(np.diff(keys))/(2*a) if separates else None})
    assert [g["distinct_balances"] for g in result] == [9,25,25]
    return result


def calculate():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    return {"registered_failure":failed_gate(config),
            "coherent_transfer":coherent_same_drop(config["two_level_excited_probability"]),
            "two_site_spectroscopy":two_sites(config)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    # Keep the archived numbers stable across the two BLAS builds.
    def clean(value):
        if isinstance(value, dict):
            return {k:clean(v) for k,v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return round(float(value),12) if isinstance(value,(float,np.floating)) else value

    raw = (json.dumps(clean(calculate()), indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != raw:
            raise SystemExit("2366 primary result mismatch")
    else:
        with path.open("xb") as f:
            f.write(raw)
    print("2366", hashlib.sha256(raw).hexdigest()[:12])
