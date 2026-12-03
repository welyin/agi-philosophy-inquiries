"""Finite page recovery and blind history tests on the two four-packet sources."""
import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL = 15


def material_words(fixed_offsets):
    words = []
    for stops in product((0, 1), repeat=2):
        for tags in product(range(3), repeat=4):
            if any(stops[k]+tags.count(k+1) != 1 for k in (0, 1)):
                continue
            marked = sum(1 << i for i, tag in enumerate(tags) if tag)
            for word in range(16):
                if word.bit_count()+sum(stops) != 2:
                    continue
                if not fixed_offsets or word == marked:
                    words.append(word)
    return words


def groups(sizes):
    offset = 0
    for size in sizes:
        yield offset, (1 << size)-1
        offset += size


def compress(paid, received, shape, sizes, inverse=False):
    # Each cluster physically keeps its first paid page. All other XORs
    # use only that cluster's old pages and pairwise comparisons of its shapes.
    if not inverse:
        received ^= paid
    for start, mask in groups(sizes):
        anchor = ((paid ^ shape) >> start) & 1
        shape_in_group = (shape >> start) & mask
        predicted = shape_in_group ^ (mask if anchor else 0)
        paid ^= (predicted & (mask-1)) << start
    if inverse:
        received ^= paid
    return paid, received


def opposing_matching(words, sizes):
    # Pair equally probable physical histories from opposite parent hands.
    masks = [mask << start for start, mask in groups(sizes)]
    edges = [[j for j, other in enumerate(words)
              if any((word ^ other) & mask == mask for mask in masks)] for word in words]
    owners = [-1]*len(words)

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if owners[j] < 0 or assign(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in range(len(words)):
        assign(i, set())
    pairs = [(i,j) for j,i in enumerate(owners) if i >= 0]
    assert len({i for i,j in pairs}) == len(pairs)
    assert all(j in edges[i] for i,j in pairs)
    return len(pairs)


def relational_only(words, sizes):
    # With unoriented comparisons, each block knows its local word up to complement.
    # A deterministic decoder chooses one of the two words for every such input.
    local = list(groups(sizes))
    strategies = [range(1 << ((m+1)//2)) for _,m in local]
    weights = Counter(words)
    best = 0
    for profile in product(*strategies):
        score = 0
        for w, weight in weights.items():
            for code, (offset, mask) in zip(profile, local):
                part = (w >> offset) & mask
                rep = min(part, mask ^ part)
                if ((code >> rep) & 1) != int(part != rep):
                    break
            else:
                score += weight
        best = max(best, score)
    return F(best, len(words))


def candidate_shape_gate(state):
    parent, shape, bank, packet = state
    if shape == 0 and bank == 0:
        return parent, 1+(parent ^ packet), packet, 0
    if packet == 0 and shape == 1+(parent ^ bank):
        return parent, 0, 0, bank
    return state


def reflect(state):
    parent, shape, bank, packet = state
    return 1-parent, (shape >> 1)+((shape & 1) << 1), bank, packet


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["birth_source"]).read_bytes())
    refund = json.loads((HERE/cfg["refund_source"]).read_bytes())
    settings = json.loads((HERE/cfg["inventory_recipe"]).read_bytes())
    assert settings["packet_count"] == cfg["packet_slots"] == 4
    assert cfg["pages_per_child"] == 2 and cfg["root_hand_prior"] == ["1/2","1/2"]
    assert settings["charges"] == [1,1] and settings["stop_gap"] == 2.5
    assert all((child, paid, got) == (s*(-1)**x, x, x)
               for s,x,child,paid,got in refund["receipt_rows_parent_input_child_paid_returned"])
    for state in product(range(2), range(4), range(2), range(2)):
        image = candidate_shape_gate(state)
        assert candidate_shape_gate(image) == state
        assert sum(image[2:]) == sum(state[2:])
        assert candidate_shape_gate(reflect(state)) == reflect(image)
    outputs = {}
    for case, fixed in [("fixed_kinetic_offsets", True), ("enabled_two_packet_kinetic_exchange", False)]:
        words = material_words(fixed)
        weights = Counter(words)
        counts = [sum(v for w,v in weights.items() if w.bit_count() == h) for h in range(3)]
        assert [str(F(n,len(words))) for n in counts] == old[case]["high_packet_count_weights"]
        assert all(len({v for w,v in weights.items() if w.bit_count()==h}) == 1 for h in range(3))
        summary = {"physical_words_with_multiplicity": len(words), "H_counts": counts,
                   "extra_page_needed_with_all_four_shapes": str(F(counts[2],len(words))),
                   "mounted_rails_far_apex_fraction": str(F(counts[1]+2*counts[2],4*len(words))),
                   "partitions": {}}
        for sizes in cfg["partitions"]:
            assert sum(sizes) == 4
            local = list(groups(sizes))
            anchors = sum(1 << offset for offset,_ in local)
            for w in weights:
                for root in (0, ALL):
                    shape = w ^ root
                    pages = compress(w, w, shape, sizes)
                    assert pages == (w & anchors, 0)
                    assert compress(*pages, shape, sizes, inverse=True) == (w,w)
                    # If the root is available, comparison resets even the local anchors.
                    assert pages[0] ^ ((shape ^ root) & anchors) == 0
            n = len(words)
            matched = opposing_matching(words, sizes)
            bound = 1-F(matched,2*n)
            if len(sizes) == 1:
                attained = 1-F(counts[2],2*n)
            else:
                attained = F(1,2)
            assert attained == bound
            audit_bits = [(2*k).bit_length() for k in sizes]
            for k, width in zip(sizes, audit_bits):
                syndromes = [0]+[1 << j for j in range(2*k)]
                codebook = {word:i for i,word in enumerate(syndromes)}
                assert all(syndromes[codebook[word]] == word for word in syndromes)
                assert 1 << (width-1) < len(codebook) <= 1 << width
            summary["partitions"]["+".join(map(str,sizes))] = {
                "permanently_free_pages_by_block": [2*k-1 for k in sizes],
                "next_receipt_pairs_without_page_transport": 4-len(sizes),
                "paid_page_single_fault_audit_with_parent_free": 8-sum(audit_bits),
                "matched_opposite_parent_histories": matched,
                "shared_hand_all_receipts_guess": str(bound),
                "relative_shapes_classical_all_receipts_guess": str(relational_only(words,sizes))}
        outputs[case] = summary
    for sizes in cfg["partitions"]:
        for shape, paid, received in product(range(16), repeat=3):
            out = compress(paid, received, shape, sizes)
            assert compress(*out, shape, sizes, inverse=True) == (paid,received)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(), indent=2) + "\n").encode()
    path = HERE/"results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2106 local audit and blank pages", hashlib.sha256(raw).hexdigest()[:12])
