"""Reachable SU(3) multiplicities, finite energy bank, independent local singlet test."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def recouplings(k, dimension):
    """Columns are normalized, generally nonorthogonal pairings of 2*k actual ends."""
    permutations = list(itertools.permutations(range(k)))
    strings = list(itertools.product(range(dimension), repeat=k))
    count = dimension**k
    matrix = np.zeros((count*count, len(permutations)))
    for column, permutation in enumerate(permutations):
        for left, digits in enumerate(strings):
            right = 0
            for i in permutation:
                right = right*dimension+digits[i]
            matrix[left*count+right, column] = 1/math.sqrt(count)
    return matrix


def local_singlet_results(pairings, k, d):
    gram = pairings.T@pairings
    assert np.linalg.matrix_rank(gram) == math.factorial(k)
    # Projection on the last ORIGINAL 3 x anti-3 pair, tested on each column.
    wave = pairings.reshape(d**(k-1),d,d**(k-1),d,-1)
    contracted = np.trace(wave, axis1=1, axis2=3).reshape(d**(2*k-2),-1)/math.sqrt(d)
    projected_gram = contracted.T@contracted
    orthonormal_probability = np.trace(np.linalg.solve(gram,projected_gram))/len(gram)
    preparation_word_probability = np.trace(projected_gram)/len(gram)
    assert abs(orthonormal_probability-1/k)<1e-12
    assert abs(preparation_word_probability-(1/k+(1-1/k)/d**2))<1e-12
    return {"rank": int(np.linalg.matrix_rank(gram)),
            "gram_eigenvalues": [round(float(x),10) for x in np.linalg.eigvalsh(gram)],
            "equilibrated_last_meson_probability": str(F(1,k)),
            "uniform_nonorthogonal_word_probability": str(F(1,k)+F(k-1,k*d*d))}


def shape_stats(weights, multiplicities):
    shell_counts = [[math.comb(n,k)*multiplicities[k]*weights[k] for k in range(n+1)] for n in (2,3)]
    a, b = map(sum,shell_counts)
    return {"weights_by_deployed_pairs":[[str(w) for w in row] for row in shell_counts],
            "shape_weights": [str(a),str(b)], "odds_six_over_four":str(F(b,a)),
            "six_probability":str(F(b,a+b))}


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    n, total, d=cfg["bank_cells"],cfg["bank_quanta"],cfg["color_dimension"]
    old_bank=json.loads((HERE.parent/"2416"/"inputs.json").read_text(encoding="utf-8"))
    assert n==2*old_bank["slots_per_branch"]
    assert total==old_bank["quanta_including_parked_slots_and_probe"]
    assert (n,total,d)==(16,6,3)
    assert cfg["face_counts"]==[4,6] and cfg["pair_energy_quanta"]==1
    ranks=[1]
    reads={}
    for k in (1,2,3):
        test=local_singlet_results(recouplings(k,d),k,d)
        ranks.append(test["rank"])
        reads[str(k)]=test
    shells=[math.comb(n,total-k) for k in range(4)]
    z=F(cfg["canonical_boltzmann"])
    canonical=[z**k for k in range(4)]
    finite, limited=[shape_stats(shells,m) for m in (ranks,[1]*4)]
    state_count=list(map(int,finite["shape_weights"]))
    m2=ranks[2]
    h=F(reads["3"]["equilibrated_last_meson_probability"])
    holdout=F(shells[0]+3*shells[1]+3*m2*shells[2]+m2/h*shells[3],state_count[0])
    assert holdout==F(finite["odds_six_over_four"])==F(158,91)
    assert F(limited["six_probability"])==F(19,32)
    assert F(shape_stats(canonical,ranks)["odds_six_over_four"])==F(26,17)
    return {"finite_shell_sizes":shells,"local_meson_reception":reads,
            "finite_global_singlet":finite,"finite_local_pair_singlets":limited,
            "six_probability_difference":str(F(finite["six_probability"])-F(limited["six_probability"])),
            "shape_odds_from_one_local_held_out_read":str(holdout),
            "canonical_global_singlet":shape_stats(canonical,ranks),
            "canonical_local_pair_singlets":shape_stats(canonical,[1]*4),
            "unrestricted_color_energy_degeneracy_per_occupancy":[d**(2*k) for k in range(4)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check or target.exists():
        if target.read_bytes()!=data:
            raise SystemExit("results differ")
    else:
        with target.open("xb") as handle:
            handle.write(data)
    print("2417 main",hashlib.sha256(data).hexdigest()[:12])
