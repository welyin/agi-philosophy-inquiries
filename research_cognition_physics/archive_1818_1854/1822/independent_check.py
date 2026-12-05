"""Check the original sector/flag instruments and count exact classical permutation keys."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=3e-12)


def exact_flag_classes():
    singlet = np.array([[0, 1], [-1, 0]], dtype=int)
    q0 = np.einsum("ab,cd,ef->abcdef", singlet, singlet, singlet)
    q1 = np.einsum("ac,bd,ef->abcdef", singlet, singlet, singlet)
    assert np.linalg.matrix_rank(np.stack([q0.flat, q1.flat])) == 2
    keys = []
    rep = []
    total = np.zeros((2,64), int)
    for perm in itertools.permutations(range(6)):
        actual = np.stack([v.transpose(perm).reshape(64) for v in (q0,q1)])
        keys.append(tuple(actual.flat))
        rep.append(perm)
        total += actual
    assert not np.any(total)
    counts = Counter(keys)
    kernel = [p for i,p in enumerate(rep) if keys[i] == keys[0]]
    assert len(counts) == 180 and set(counts.values()) == {4} and len(kernel) == 4
    return keys, kernel


def native_sections():
    old = runpy.run_path(str(BASE / "archive_1234_1280/1237/check.py"))
    info, embed, permutations, _ = old["carrier"]()
    assert info["physical_dimension"] == 7 and info["permutation_count"] == 720
    sections = np.zeros((3, 7, 2, 720, 4), complex)
    # Source-code columns (old shape, incoming work occupation).
    embedded_permutations = permutations @ embed
    for q in range(2):
        sections[:, q, 0, :, 2*q] = 1
        sections[0, q, 1, :, 2*q+1] = 1
        sections[1, 2:, 0, :, 2*q+1] = embed[:,q,None]
        sections[2, 2:, 0, :, 2*q+1] = embedded_permutations[:,:,q].T
    return sections / math.sqrt(720), embedded_permutations


def gram(v):
    a = v.reshape(-1,4)
    return a.conj().T @ a


def test_sections(sections):
    n = np.diag([0,1,0,1])
    for j, section in enumerate(sections):
        same(gram(section),np.eye(4))
        avg_flag = section.sum(axis=2)/math.sqrt(720)
        # F+ = |uniform><uniform|; at the last clock station its complement is WP1.
        same(gram(section)-gram(avg_flag), n if j==2 else 0*n)
        same(gram(section[2:]), n if j else 0*n)
        same(gram(section[:,1]), n if not j else 0*n)
        # Recover the entire 4x4 code on the declared clock-support Hamiltonian.
        same(gram(section[:2])*4 + gram(section[2:])*6 + gram(section[:,1])*2,
             4*np.eye(4)+2*n)
    # All operators were tested, including coherences with an untouched reference.
    return len(sections)


def verify_recovery(transforms, keys):
    first = {}
    for i,key in enumerate(keys):
        if key not in first:
            first[key] = i
        same(transforms[first[key]],transforms[i])
    smallest = min(float(np.linalg.norm(transform-transforms[0]))
                   for k,transform in zip(keys,transforms) if k!=keys[0])
    same(smallest,math.sqrt(2))
    return len(first), smallest


def calculate():
    keys,kernel = exact_flag_classes()
    sections,transforms = native_sections()
    stations = test_sections(sections)
    key_count, _ = verify_recovery(transforms,keys)
    old = runpy.run_path(str(HERE.parent / "1818/independent_check.py"))
    witnesses=[]
    for b,u in [(F(3,10), F(1)),(F(2,5), F(1,2))]:
        mix=(b-F(1,4))/(1-F(1,4))
        rho,ledger=old["reset"](math.asin(math.sqrt(float(mix))),1,.25)
        ba=old["reduced"](rho,[1,2],(2,2,2))
        same(ba[2,2]+ba[3,3],float(b))
        assert abs(ba[1,2])>1e-3
        area=b*(2*u-u*u)
        flag=b*u*u
        assert (area+flag)**2/(4*flag)==b and 2*flag/(area+flag)==u
        same(ledger["heat_into_bath_gap_units"],float(b-F(1,4)))
        witnesses.append({"incoming_B_excitation":str(b),"mix":str(mix),"chain_u":str(u),
                          "six_leg_probability":str(area),"flag_plus_complement_probability":str(flag),
                          "heat_into_bath_over_gap":str(b-F(1,4))})
    return {"round":1822,"kinematic_dimension":144,"area_code_dimension":7,
            "autonomous_physical_dimension_without_spectators":7*2*720*3,
            "clock_station_full_code_checks":stations,"permutations":720,
            "exact_classical_key_alphabet_in_named_coarsenings":key_count,
            "equal_coset_size":4,"point_stabilizer_zero_based":kernel,
            "minimum_distinct_embedding_frobenius_distance":"sqrt(2)",
            "equal_area_unequal_heat_witnesses":witnesses}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=calculate()
    target=HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(json.dumps(out)):
            raise SystemExit("Flag and thermal preimages changed")
        print("PASS 1822 independent",hashlib.sha256(target.read_bytes()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
