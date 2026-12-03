"""Shor teleportation: exact logical Bell maps and erased raw reports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


TRIPLES = [0b111 << (3*b) for b in range(3)]
ALL = 511


def parity(word):
    return bin(word).count("1") % 2


def prepare():
    code = {}
    for pattern in range(8):
        word = sum(triple for b, triple in enumerate(TRIPLES) if (pattern >> b) & 1)
        code[word] = (-1)**parity(pattern)
    return code


def physical_labels():
    # Each exact integer matrix is 8 V^T X^x Z^z V. The nine X
    # flags occupy the low bits of the label and Z flags the high bits.
    code = prepare()
    logical = {}
    for x in range(512):
        if not any((word ^ x) in code for word in code):
            continue
        for z in range(512):
            matrix = [0, 0, 0, 0]
            for word, sign in code.items():
                output_sign = code[word ^ x]
                phase = (-1)**parity(z & word)
                matrix[0] += phase
                matrix[1] += phase*sign
                matrix[2] += phase*output_sign
                matrix[3] += phase*output_sign*sign
            if not any(matrix):
                continue
            assert sorted(map(abs, matrix)) == [0, 0, 8, 8]
            flip = int(matrix[0] == 0)
            sign = int(min(matrix) < 0 < max(matrix))
            assert flip == parity(z & TRIPLES[0])
            assert sign == parity(x)
            logical[x | z << 9] = flip + 2*sign
    assert sorted(Counter(logical.values()).values()) == [256]*4
    return logical


def loss_test(logical, keep):
    possible = {}
    for label, correction in logical.items():
        record = label & keep
        possible.setdefault(record, Counter())[correction] += 1
    sizes = set()
    for corrections in possible.values():
        assert len(set(corrections.values())) == 1
        sizes.add(len(corrections))
    assert len(sizes) == 1
    return sizes.pop()


def clean(logical):
    summary = [[0, 0, 0] for _ in range(10)]
    for loss in range(512):
        keep = ALL ^ loss
        xs = any((loss & triple) == triple for triple in TRIPLES)
        zs = all(loss & triple for triple in TRIPLES)
        unread = int(xs)+int(zs)
        h = loss_test(logical, keep | (keep << 9))
        assert h == 2**unread
        summary[bin(loss).count("1")][unread] += 1
    minimal = (1 << 0) | (1 << 3) | (1 << 6) | (TRIPLES[0] << 9)
    assert loss_test(logical, minimal) == 1
    assert all(loss_test(logical, minimal ^ (1 << j)) == 2
               for j in range(18) if minimal & (1 << j))
    return summary


def adaptive(label):
    reads = 0
    def bit(i):
        nonlocal reads
        reads += 1
        return (label >> i) & 1
    def check_group(group):
        first = 9+3*group
        return bit(first) ^ bit(first+1) ^ bit(first+2)
    sign = 0
    suspect = None
    for group in range(3):
        first = 3*group
        left, right = bit(first), bit(first+1)
        if left == right:
            sign ^= left
        else:
            assert suspect is None
            suspect = group
            sign ^= bit(first+2)
    if suspect is None:
        a, b = check_group(0), check_group(1)
        flip = a if a == b else check_group(2)
    else:
        flip = check_group((suspect+1) % 3)
    return flip + 2*sign, reads


def one_error(logical):
    answers = {}
    errors = [0]
    for j in range(9):
        errors += [1 << j, 1 << (9+j), (1 << j) | (1 << (9+j))]
    for raw, action in logical.items():
        for error in errors:
            noisy = raw ^ error
            assert answers.setdefault(noisy, action) == action
    sizes = set()
    for label, target in answers.items():
        answer, reads = adaptive(label)
        assert answer == target
        sizes.add(reads)
    assert sizes == {10, 12, 15}
    witnesses = []
    for lost in range(18):
        group, leaf = divmod(lost, 9)
        triple = leaf//3
        if group == 0:
            other = [i for i in range(3*triple, 3*triple+3) if i != leaf]
        else:
            other = [9+3*i for i in range(3) if i != triple]
        missing = 1 << lost
        left, right = (1 << j for j in other)
        assert logical[missing ^ left ^ right] != 0
        assert answers[left] == 0
        assert answers[left ^ missing] == logical[missing ^ left ^ right]
        witnesses.append([lost, *other, answers[left ^ missing]])
    return len(answers), witnesses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logical = physical_labels()
    count, witnesses = one_error(logical)
    payload = dict(clean_labels=len(logical), labels_with_one_old_error=count,
                   erased_leaf_sets_by_count_and_h_1_2_4=clean(logical),
                   lost_bit_alternative_error_bits_logical_difference=witnesses)
    data = (json.dumps(payload, indent=2)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
        print(payload["erased_leaf_sets_by_count_and_h_1_2_4"])
    print("2677 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
