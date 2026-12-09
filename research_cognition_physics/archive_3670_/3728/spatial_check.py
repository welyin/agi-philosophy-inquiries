"""Sharp transfer of a single line's spatial average and an implementable matched mask."""
import argparse
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def normalize(row):
    return [v/sum(row) for v in row]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def analyze():
    electron = [F(1), F(3,5), F(2,5)]
    gallium = electron[::-1]
    e, g = normalize(electron), normalize(gallium)
    measured = F(4,5)
    vertices = []
    # A vertex of the cube cut by one equality has at least two fixed coordinates.
    for free in range(3):
        fixed = [k for k in range(3) if k!=free]
        for pair in itertools.product([F(0),F(1)], repeat=2):
            p = [F(0)] * 3
            for k,value in zip(fixed,pair):
                p[k] = value
            p[free] = (measured-dot(e,p))/e[free]
            if 0<=p[free]<=1:
                assert dot(e,p)==measured
                vertices.append((dot(g,p),p))
    low, high = min(vertices),max(vertices)
    c = min(ei/gi for ei,gi in zip(electron,gallium))
    mask = [c*gi/ei for ei,gi in zip(electron,gallium)]
    joint = [x*y for x,y in zip(mask,electron)]
    assert normalize(joint)==g and all(0<=p<=1 for p in mask)
    tv = sum(abs(x-y) for x,y in zip(e,g))/2
    # Both detectors see the same reconstructed shell totals under a flat calibration.
    # An inner/outer interchange on Ga alone changes its true accepted spatial measure.
    swapped = g[::-1]
    witness = [F(1),F(0),F(0)]
    return {
        "training":float(measured),
        "initial_kernels":[list(map(float,e)),list(map(float,g))],
        "sharp_min_max_with_witnesses":[[float(v),list(map(float,p))] for v,p in [low,high]],
        "total_variation_before_matching":float(tv),
        "optimal_mask_in_existing_electron_stream":list(map(float,mask)),
        "retained_fraction_of_original_electron_sample":float(sum(joint)/sum(electron)),
        "final_common_normalized_kernel":list(map(float,normalize(joint))),
        "wrong_true_shells_equal_flat_calibration_bias_example":float(abs(dot(g,witness)-dot(swapped,witness))),
        "illustrative_relative_statistical_error_factor_for_same_unweighted_yield":math.sqrt(float(sum(electron)/sum(joint)))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = analyze()
    file = HERE/"spatial_results.json"
    if args.check:
        assert json.loads(file.read_text(encoding="utf8")) == out
        print("3728 independent spatial acceptance, exact rational vertices and bounded thinning OK")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
