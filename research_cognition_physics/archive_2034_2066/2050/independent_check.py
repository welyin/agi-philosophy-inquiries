"""Which physical receipts on the four-leaf transport can preserve its qutrit?"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
WORDS = list(itertools.combinations(range(4), 2))
PAIRS = [(0, 5), (1, 4), (2, 3)]
CODE = np.zeros((6, 3))
for k, (u, v) in enumerate(PAIRS):
    CODE[u, k], CODE[v, k] = 1 / math.sqrt(2), -1 / math.sqrt(2)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-13, rtol=0)


def edge_pulses():
    transport = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2010" / "check.py"))
    contact = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2008" / "check.py"))["next_state"]
    high = (-1, 1, -1, 1)
    paths = []
    for word in WORDS:
        low = tuple(1 if j in word else -1 for j in range(4))
        start = low, high, -1, 3
        end, history = transport["move"](start, range(4), contact, 4)
        assert end == (high, low, -1, 3)
        back, _ = transport["move"](end, reversed(range(4)), contact, 4)
        assert back == start
        prev = -1
        amp = 1j**0
        for flux, level in history:
            assert level == 3 - ((flux+1)//2)**2
            if flux != prev:
                # Same elementary link and its true adjoint on the return.
                phi = .153 + .271 * min(flux, prev)
                direction = 1 if flux > prev else -1
                amp *= -1j * direction * np.exp(1j * direction * phi)
            prev = flux
        close(amp, 1)
        paths.append(history)
    return paths


def partitions(n):
    def extend(labels):
        if len(labels) == n:
            yield tuple(labels)
        else:
            for v in range(max(labels)+2):
                yield from extend(labels + [v])
    yield from extend([0])


def normalized_pages(labels):
    names = {}
    return tuple(names.setdefault(y, len(names)) for y in labels)


def branch_recovery(labels):
    counts = []
    f = 0.0
    for y in dict.fromkeys(labels):
        q = np.diag([int(v == y) for v in labels])
        k = q @ CODE
        sizes = [sum(labels[w] == y for w in pair) for pair in PAIRS]
        s = np.sqrt(np.array(sizes) / 2)
        active = s > 0
        # Polar decoder on the used branch support; its complement can be
        # sent to any fixed output by a trace-preserving completion.
        isometry = np.zeros_like(k)
        isometry[:, active] = k[:, active] / s[active]
        close(isometry.T @ k, np.diag(s))
        f += abs(np.trace(isometry.T @ k))**2 / 9
        counts.append(sizes)
    return f, counts


def material_one_leaf_decoder(address):
    # Neutral coin |- >, controlled exchange of complementary material words,
    # then erase the coin using the selected occupancy and the public bit.
    complement = np.eye(6)[::-1]
    for y in (0, 1):
        selected = np.array([int(address in w) for w in WORDS]) == y
        projected = np.diag(selected) @ CODE
        corrected = (np.eye(6) - complement) @ projected / math.sqrt(2)
        close(corrected, CODE / math.sqrt(2))
        for k in range(3):
            for word in PAIRS[k]:
                if selected[word]:
                    for coin in (0, 1):
                        out = 5-word if coin else word
                        assert coin ^ int(address in WORDS[out]) ^ y == 0
    # Implement J by a permutation selected with the unchanged unordered
    # pairing. The third and second pairings can use the same wire layout.
    layouts = [(2, 3, 0, 1), (1, 0, 3, 2), (1, 0, 3, 2)]
    for k, pair in enumerate(PAIRS):
        for w in pair:
            out = tuple(sorted(layouts[k][i] for i in WORDS[w]))
            assert WORDS.index(out) == 5-w


def weak_readout(overlap):
    # U_23(pi/4); its true inverse is the blind receiver challenge.
    wire = (0, 2, 1, 3)
    swap = np.zeros((6, 6))
    for k, w in enumerate(WORDS):
        swap[WORDS.index(tuple(sorted(wire[i] for i in w))), k] = 1
    pulse = (np.eye(6) - 1j*swap) / math.sqrt(2)
    psi = pulse @ CODE[:, 0]
    groups = np.array([0, 1, 1, 1, 1, 0])
    gram = np.where(groups[:, None] == groups[None, :], 1.0, overlap)
    restored = pulse.conj().T @ (np.outer(psi, psi.conj())*gram) @ pulse
    physical_hit = np.trace(restored[np.ix_(PAIRS[0], PAIRS[0])]).real
    # Trace the pointer after its controlled interaction with half of a
    # maximally entangled logical qutrit. Isolated lab partner is untouched.
    bell = CODE.reshape(18) / math.sqrt(3)
    rho = np.outer(bell, bell) * np.kron(gram, np.ones((3, 3)))
    f = float(bell @ rho @ bell)
    close(physical_hit, (1 + overlap)/2)
    close(f, (1 + 8*physical_hit)/9)
    return [round(float(x), 12) for x in (overlap, physical_hit, f)]


def calculate():
    history = edge_pulses()
    exact = []
    for page in partitions(6):
        f, counts = branch_recovery(page)
        if all(len(set(row)) == 1 for row in counts):
            exact.append(page)
            close(f, 1)
        else:
            assert f < 1-1e-9
    leaf_pages = {normalized_pages([k in w for w in WORDS]) for k in range(4)}
    assert set(exact) == {(0,)*6} | leaf_pages
    for j in range(4):
        material_one_leaf_decoder(j)
    examples = {}
    for name, page in {
        "first_work_level": [h[0][1] for h in history],
        "second_work_level": [h[1][1] for h in history],
        "second_field_energy_quarters": [h[1][0]**2 for h in history],
        "second_signed_flux": [h[1][0] for h in history],
    }.items():
        f, counts = branch_recovery(page)
        examples[name] = {"pages_in_word_order": page, "counts": counts,
                          "optimal_partner_fidelity": round(float(f), 12)}
    close(examples["second_field_energy_quarters"]["optimal_partner_fidelity"],
          (5+2*math.sqrt(2))/9)
    return {"word_order": ["".join(str(i+1) for i in w) for w in WORDS],
            "inequivalent_hard_partitions": sum(1 for _ in partitions(6)),
            "perfect_partitions_ignoring_names": len(exact),
            "actual_mid_scan": examples,
            "pointer_overlap_inverse_material_hit_partner_fidelity":
                [weak_readout(v) for v in (0, .5, 1)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    output = HERE / "independent_results.json"
    if args.check:
        assert json.loads(output.read_bytes()) == result
    else:
        output.write_bytes(data.encode())
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
