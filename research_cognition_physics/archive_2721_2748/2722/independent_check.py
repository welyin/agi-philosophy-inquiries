"""Independent finite check of arrangement, causal margin, and serial rail transport."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json
import sys

import numpy as np


def cube_orderings():
    edges = [(v, v ^ bit) for v in range(8) for bit in (1, 2, 4) if v < (v ^ bit)]
    widths = Counter()
    for sites in permutations(range(8)):
        bandwidth = max(abs(sites[v] - sites[w]) for v, w in edges)
        widths[bandwidth] += 1
    assert len(edges) == 12 and sum(widths.values()) == 40320
    assert min(widths) == 4
    return dict(sorted(widths.items()))


def transport_subspace():
    # Columns record the images of an entire two-dimensional logical code,
    # including their relative phase. Linear equality extends to every partner.
    cases = 0
    largest_distance = 0
    longest_pulses = 0
    for cells in (2, 3, 8, 13):
        for start in range(cells):
            for finish in range(cells):
                if start == finish:
                    continue
                iso = np.eye(2 * cells, dtype=complex)[:, 2 * start:2 * start + 2].copy()
                pulses = 0

                def full_exchange(i, j):
                    nonlocal pulses
                    iso[[i, j], :] = -1j * iso[[j, i], :]
                    pulses += 1

                step = 1 if finish > start else -1
                for current in range(start, finish, step):
                    nxt = current + step
                    full_exchange(2 * current, 2 * nxt + 1)
                    full_exchange(2 * current + 1, 2 * nxt)
                distance = abs(finish - start)
                if distance % 2 == 1:
                    full_exchange(2 * finish, 2 * finish + 1)
                ideal = np.zeros_like(iso)
                ideal[2 * finish:2 * finish + 2, :] = np.eye(2)
                phase = (-1j) ** (distance + distance % 2)
                assert np.array_equal(iso, phase * ideal)
                assert pulses == 2 * distance + distance % 2
                # Compare the actual Choi state, retaining the isolated partner.
                choi = iso.ravel() / np.sqrt(2)
                target = ideal.ravel() / np.sqrt(2)
                assert np.allclose(np.outer(choi, choi.conj()),
                                   np.outer(target, target.conj()), atol=1e-14, rtol=0)
                cases += 1
                largest_distance = max(largest_distance, distance)
                longest_pulses = max(longest_pulses, pulses)
    return {"ordered_routes_checked": cases, "largest_distance": largest_distance,
            "largest_pulse_count": longest_pulses, "exact_code_isometry_up_to_global_phase": True}


def before_the_signal():
    # Order is reference R, source S, Alice's resource L, and Bob's resource B.
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    example_receiver_excitations = (0., 0.25, 0.5, 1.)
    source_mix = np.eye(4, dtype=complex)
    source_mix[[2, 3]] = source_mix[[3, 2]]
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    local_gate = np.kron(hadamard, np.eye(2)) @ source_mix
    fidelities = []
    for p in example_receiver_excitations:
        resource = np.array([np.sqrt(1-p), 0, 0, np.sqrt(p)], dtype=complex)
        joint = np.kron(bell, resource).reshape(2, 4, 2)
        after = np.einsum("mn,rnb->rmb", local_gate, joint)
        # Alice can measure both local bits. Bob has not received the record.
        bob_and_ref = np.einsum("rmb,smd->rbsd", after, after.conj()).reshape(4, 4)
        replacement = np.kron(np.eye(2) / 2, np.diag([1 - p, p]))
        assert np.allclose(bob_and_ref, replacement, atol=1e-14, rtol=0)
        click = np.vdot(bell, bob_and_ref @ bell).real
        assert abs(click - 0.25) < 1e-14
        fidelities.append(round(float(click), 12))
    return {"receiver_population_examples": list(example_receiver_excitations),
            "bell_accept_before_causal_arrival": fidelities,
            "bell_accept_ideal": 1, "trace_distance_lower_bound": "3/4"}


def main():
    return {"round": 2722, "cube_layouts_by_largest_edge_span": cube_orderings(),
            "native_crossed_rails": transport_subspace(),
            "destination_without_a_causal_signal": before_the_signal()}


if __name__ == "__main__":
    data = json.dumps(main(), ensure_ascii=False, indent=2) + "\n"
    out = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert out.read_text(encoding="utf-8") == data
    else:
        out.write_text(data, encoding="utf-8")
    print("2722 independent verified", sha256(data.encode()).hexdigest()[:12])
