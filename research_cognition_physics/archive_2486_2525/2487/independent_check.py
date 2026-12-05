"""Full-chain spin-flip test; --archive optionally re-extracts the two raw rows."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE_HASH = "f261d546615807dfb52e05989041359652b25b67efd3895e4eef611e2e11cc61"
RAW = {
    "GS": ({23:2, 24:6, 25:20, 26:95, 27:48, 28:13, 29:9, 30:4, 31:1, 32:1, 33:1},
           (83, 89), "ee4737a8b111ebfebd4502b4bb540ccddc2f049d06d32d01d4009edea863b135"),
    "ES": ({17:1, 24:3, 25:19, 26:88, 27:63, 28:20, 29:4, 33:1, 34:1},
           (87, 90), "b2f33c879d14c1a4c516df86ac8d2ae458db27b6b433a8688a5fd548fd5c2c18")
}


def check_archive(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE_HASH
    with zipfile.ZipFile(path) as archive:
        for name, (saved, halves, member_hash) in RAW.items():
            data = archive.read("RawData/dataRawParam_" + name + "_Delta_1.mat")
            assert hashlib.sha256(data).hexdigest() == member_hash
            assert data[126:128] == b"IM"
            arrays = {}
            offset = 128
            while offset < len(data):
                tag, size = struct.unpack_from("<II", data, offset)
                assert tag == 15
                block = zlib.decompress(data[offset+8:offset+8+size])
                offset += 8 + size
                assert struct.unpack_from("<I", block)[0] == 14
                dims = struct.unpack_from("<ii", block, 32)
                name_size = struct.unpack_from("<I", block, 44)[0]
                variable = block[48:48+name_size].decode()
                value_offset = 48 + 8*((name_size+7)//8)
                kind, data_size = struct.unpack_from("<II", block, value_offset)
                dtype = {2: np.dtype("u1"), 9: np.dtype("<f8")}[kind]
                assert data_size == math.prod(dims)*dtype.itemsize
                values = np.frombuffer(block, dtype, count=math.prod(dims), offset=value_offset+8)
                arrays[variable] = values.reshape(dims, order="F")
            history = arrays["combtomohistory"]
            basis, = np.flatnonzero(np.all(history >= 5, axis=1))
            assert basis == 242 and np.all(history[basis] == 5)
            raw_row, = arrays["combdatasorted"][arrays["combdatasorted"][:, 0] == basis, 1:]
            assert len(raw_row) == 200 and np.all(raw_row == raw_row.astype(np.int64))
            bright = [int(value).bit_count() for value in raw_row]
            assert Counter(bright) == saved
            assert tuple(sum(k >= 26 for k in part) for part in (bright[:100], bright[100:])) == halves


def upper_tail(k, n, prob):
    return math.fsum(math.comb(n,i)*prob**i*(1-prob)**(n-i) for i in range(k,n+1))


def one_sided_lower(k, n, alpha):
    lo, hi = 0., 1.
    for _ in range(64):
        mid = (lo+hi)/2
        if upper_tail(k, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def binary_cost(p):
    return p*math.log(2*p) + (1-p)*math.log(2*(1-p))


def calculate():
    error = 51*.001
    result = {}
    for name, (counts, halves, _) in RAW.items():
        total = sum(counts.values())
        k = sum(number for weight,number in counts.items() if weight >= 26)
        assert total == 200 and k == sum(halves)
        symmetry_cost = sum(number/total*math.log(2*number/(number+counts.get(51-weight,0)))
                            for weight, number in counts.items())
        low = one_sided_lower(k, total, .025)
        true_low = max(.5, low-error)
        assert math.log(2) >= symmetry_cost >= binary_cost(k/total)
        result[name] = {
            "bright_count_histogram": {str(w):c for w,c in sorted(counts.items())},
            "two_original_halves_100_each_negative_magnetization": halves,
            "negative_magnetization_per_200": k,
            "raw_probability_lower_one_sided_97p5": round(low,10),
            "null_binomial_tail_max_given_uniform_per_ion_read_error": float(f"{upper_tail(k,total,.5+error):.12g}"),
            "true_trace_distance_lower_simultaneous_95pct": round(true_low-.5,10),
            "true_symmetry_entropy_gain_lower_nats_simultaneous_95pct": round(binary_cost(true_low),10),
            "empirical_full_histogram_symmetry_cost_nats_unadjusted": round(symmetry_cost,10),
            "virtual_symmetrization_negative_rate": .5,
        }
    return {"round":2487,"source_sha256":ARCHIVE_HASH,"basis_id":242,
            "n_ions":51,"per_ion_error_ceiling_assumed":.001,"counts":result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    if args.archive:
        check_archive(args.archive)
    output = json.dumps(calculate(), indent=2) + "\n"
    target = HERE/"independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == output
    else:
        target.write_text(output, encoding="utf-8")
    print("2487 independent",hashlib.sha256(output.encode()).hexdigest()[:12])
