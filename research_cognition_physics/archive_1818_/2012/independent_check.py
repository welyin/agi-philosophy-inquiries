"""A finite orientation supply and a conserved-moment obstruction to exact recoding."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(x, y):
    np.testing.assert_allclose(x, y, atol=8e-13, rtol=0)


def spin_square(n):
    # J^2 = sum_{i<j} S_ij + n(4-n)/4 on n two-state sites (hbar=1).
    dim = 2**n
    matrix = n*(4-n)/4*np.eye(dim)
    for address in product((0,1), repeat=n):
        column = np.ravel_multi_index(address, (2,)*n)
        for i, j in combinations(range(n),2):
            other = list(address)
            other[i], other[j] = other[j], other[i]
            row = np.ravel_multi_index(tuple(other), (2,)*n)
            matrix[row, column] += 1
    return matrix


def conversion_probability(n):
    surviving = math.cos(math.pi/(2*n))**n
    return (1+surviving)**2/4


def calculate():
    old = runpy.run_path(str(HERE/"../2009/check.py"))
    config = json.loads((HERE/"../2009/inputs.json").read_bytes())
    born, _, _ = old["born_records"](config)
    words = [list(w) for w in product((0,1),repeat=4) if sum(w)==2]
    all_words = list(product((0,1),repeat=4))
    words_three = list(product((0,1),repeat=3))
    # Old signed computational convention: bit zero is the positive Y line.
    triples = [w for w in words_three if w.count(0)==1]
    up = np.eye(16)[:,[all_words.index((0,)+w) for w in triples]]
    down = np.eye(16)[:,[all_words.index(tuple(1-x for x in (0,)+w)) for w in triples]]
    source = (up-down)/np.sqrt(2)
    close(np.linalg.norm(source.conj().T @ born[0])**2,.5)
    close(spin_square(4) @ source, 2*source)
    target = np.eye(8)[:,[words_three.index(w) for w in triples]]
    compressed = target.T @ spin_square(3) @ target
    close(np.linalg.eigvalsh(compressed), [.75,.75,3.75])
    sector = np.eye(16)[:,[all_words.index(tuple(w)) for w in words]]
    j = up @ down.T + down @ up.T
    operations = old["permute_compact"]
    sum_pairs = sum(operations(words,0,a) @ operations(words,b,c)
                    for a,b,c in ((1,2,3),(2,1,3),(3,1,2)))
    close(sector @ (sum_pairs-np.eye(6)) @ sector.T/2, j)
    neutral = (np.eye(16)-1j*j)/np.sqrt(2)
    # Only its restriction to the two-positive sector is used for a successful output.
    close((neutral@sector).conj().T @ neutral @ sector,np.eye(6))
    swap = np.eye(4)[[0,2,1,3]]
    examples = {}
    for n in (1,2,4,16,64,123,128):
        angle = -math.pi/(2*n)
        gate = (math.cos(angle)*np.eye(4)-1j*math.sin(angle)*swap).reshape(2,2,2,2)
        stay, jump = gate[:,0,:,0], gate[:,1,:,0]
        close(stay.conj().T @ stay+jump.conj().T @ jump,np.eye(2))
        all_return = np.linalg.matrix_power(stay,n)
        conversion = up.T @ neutral @ np.kron(all_return,np.eye(8)) @ source
        p = conversion_probability(n)
        close(conversion,1j*math.sqrt(p)*np.eye(3))
        # Every possible single changed supply puts the quartet in the 3-positive sector.
        # No further jump can then occur. All neutral processing preserves that sector.
        lost = 0.
        for i in range(n):
            operator = np.linalg.matrix_power(stay,n-i-1) @ jump @ np.linalg.matrix_power(stay,i)
            affected = np.kron(operator,np.eye(8)) @ source
            close(sector.T @ affected, np.zeros((6,3)))
            prob = (affected.conj().T @ affected)[0,0].real
            close(affected.conj().T @ affected, prob*np.eye(3))
            lost += prob
        other_flag = down.T @ neutral @ np.kron(all_return,np.eye(8)) @ source
        second = float(abs(other_flag[0,0])**2)
        close(p+second+lost,1)
        examples[str(n)] = {k: round(float(v),12) for k,v in (
            ("accepted_unknown_and_partner",p), ("two_positives_wrong_flag",second),
            ("one_supplier_sign_changed",lost))}
    first = {str(percent):next(i for i in range(1,2000)
                               if conversion_probability(i)>=percent/100)
             for percent in (90,99,99.9)}
    return {"source_spin_squared":2, "target_compressed_spin_squared":["3/4","3/4","15/4"],
            "reference_examples":examples, "first_reference_count_for_percent_in_this_protocol":first,
            "joint_trace_error_floor_with_16_signs_total":str(Fraction(6,16*18))}


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("Finite reference conversion changed")
    else:
        path.write_bytes(data)
    print("2012 independent",sha256(data).hexdigest()[:12])
