"""Check two reversible seam mechanisms on the original common and disappearing faces."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path


def populations(size, load):
    return [comb(size+n,load) for n in (3,4,6)]


def all_states(size, n, load):
    return {sum(1 << i for i in occupied) for occupied in combinations(range(size+n),load)}


def count_edges(size, load):
    small, large = all_states(size,4,load), all_states(size,6,load)
    # In the routed model the disappearing slot is coherently relabelled as new slot 1.
    # In the empty-only model it must be empty on either side of the partial bijection.
    common = {bits for bits in small if (bits >> (size+3)) == 0}
    assert small.issubset(large) and common.issubset(small)
    maps = {}
    for label, domain in [("all_disappearing_empty", common), ("one_coherent_route",small)]:
        # Same bit pattern but different actual shape. Each edge exchanges its two endpoints.
        vertices = {(4,s) for s in small}|{(6,s) for s in large}
        perm = {item: ((10-item[0],item[1]) if item[1] in domain else item) for item in vertices}
        assert set(perm.values())==vertices
        assert all(perm[perm[key]]==key and perm[key][1].bit_count()==load for key in vertices)
        plus = sum(perm[(4,s)][0]==6 for s in small)
        minus = sum(perm[(6,s)][0]==4 for s in large)
        assert plus == minus == len(domain)
        maps[label] = [plus,minus]
    return {"sector_counts":[len(small),len(large)],"forward_reverse_counts":maps}


def rates(a,b,c):
    # a,b,c are the positive three-, four-, and six-face state weights at the fixed energy.
    result = {}
    weights = [("empty_seam",a),("coherent_relocation",b)]
    for name, common_weight in weights:
        forward, reverse = common_weight/b, common_weight/c
        assert (forward/reverse) == c/b
        occupation_after = F(1,2) + F(1,4)*(forward-reverse)
        result[name]={"four_to_six_given_attempt":round(float(forward),10),
                      "six_to_four_given_attempt":round(float(reverse),10),
                      "six_after_half_attempt_rate":round(float(occupation_after),10)}
    result["equilibrium_six_probability"]=round(float(c/(b+c)),10)
    return result


def results():
    rows={}
    for size,load in ((7,2),(127,32)):
        a,b,c=map(F,populations(size,load))
        rows[f"M{size}_L{load}"]=rates(a,b,c)
    r=F(4,3)
    fitted=rates(r**3,r**4,r**6)
    assert abs(fitted["empty_seam"]["six_after_half_attempt_rate"]-float(F(149,256)))<1e-12
    assert abs(fitted["coherent_relocation"]["six_after_half_attempt_rate"]-float(F(39,64)))<1e-12
    return {"finite_enumeration_M5_L2":count_edges(5,2),"finite_shells":rows,
            "canonical_beta_gap_log3":fitted,
            "conserved_routed_occupied_contrast_per_four_face_start_at_half_attempt_rate":0.125}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    check=cli.parse_args().check
    payload=(json.dumps(results(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if check or path.exists():
        if path.read_bytes()!=payload:
            raise ValueError("Seam check differs from saved results")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("2411 independent",sha256(payload).hexdigest()[:12])
