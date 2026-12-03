"""Two true shell energy increments, a three-state local tag, and a reciprocal carrier."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import json
from math import isclose, log, sqrt
from pathlib import Path


def compressed_roundtrip():
    # C and S are the two source/recipient endpoints; T is an actual occupied carrier.
    def swap(x, a, b):
        return b if x == a else a if x == b else x
    def transit(x):
        x = swap(x, "C", "T")
        x = swap(x, "S", "T")
        return swap(x, "C", "T")
    assert {x: transit(x) for x in "CTS"} == {"C":"S","S":"C","T":"T"}


def shell():
    a, b, M, center, step = 10., 30., .4, .12, .0001255055343
    def at(mu):
        m = mu*(1-mu/(2*a))
        xa, xb = 1-mu/a, sqrt(1-2*m/b)
        # Rationalized form of b [X_b(m) - X_b(M)].
        outer = 2*(M-m)/(xb+sqrt(1-2*M/b))
        return {"inner_proper":mu,"outer_proper":outer,"intermediate_mass":m,"clock_ratio":xa/xb}
    points = [at(center+i*step) for i in [-1,0,1]]
    q = [points[j]["outer_proper"]-points[j+1]["outer_proper"] for j in range(2)]
    assert all(v>0 for v in q) and isclose(q[1],.00012449491839,abs_tol=2e-14)
    n = points[1]["clock_ratio"]
    secant = sum(q)/(2*step)
    assert min(x["clock_ratio"] for x in points) < secant < max(x["clock_ratio"] for x in points)
    return {"fixed_radii_and_ADM":[a,b,M],"points_minus_center_plus":points,
            "inner_gap":step,"outer_two_positive_gaps":q,"secant_beta_a_over_beta_b":secant,
            "center_clock_n":n}


def read_joint(pairs, r, s):
    """Measured full-transfer probability; an independently chosen address is not data."""
    return pairs.get((r,s),F())


def count():
    center = {(r,s):F(1,9) for r in range(3) for s in range(3)}
    matched = {(r,r):F(1,3) for r in range(3)}
    paired_return = {(0,0):F(1)}
    endpoint = F(1,4)
    def three(probs):
        return [read_joint(probs,r,0) for r in range(3)]
    def stats(probs):
        rates = three(probs)
        return {"center_out_three_settings":rates,"endpoint_back":endpoint,
                "fixed_port_forward_over_reverse":rates[0]/endpoint,
                "uniform_one_local_port_rate":sum(rates)/3,
                "uniform_two_ports_rate":sum(read_joint(probs,r,s) for r,s in center)/9}
    assert three(center)==[F(1,9)]*3 and three(matched)==[F(1,3),0,0]
    for perm in permutations(range(3)):
        matrix = {(r,s):F(1,3) for r,s in enumerate(perm)}
        assert sum(three(matrix))/3 == F(1,9)
    # The two input states may even be coherent with an isolated old reference.
    # As operators, average of |r,0><r,0| is I x |0><0| / 3;
    # average over both indices is I_9 / 9. Verify on all matrix units.
    for i in center:
        for j in center:
            one = sum(F((r,0)==i==j,3) for r in range(3))
            two = sum(F((r,s)==i==j,9) for r,s in center)
            assert one==F(i==j and i[1]==0,3) and two==F(i==j,9)
    expected = (F(4,9), F(4,3))
    return {"endpoint_state_counts_minus_center_plus":[4,9,4],
            "fresh_product":stats(center),"hidden_matched_labels":stats(matched),
            "after_successful_back_transfer_same_material":stats(paired_return),
            "two_edge_log_ratio_products":[round(2*log(float(x)),12) for x in expected],
            "source_times_half_route_per_original_before_extra_readiness":{
                "fresh_out":F(2,25)*F(1,2)*F(1,9),"correlated_out":F(2,25)*F(1,2)*F(1,3)},
            "max_per_rate_absolute_error_for_both_signs_strict":F(1,24)}


def stable(value):
    if isinstance(value,F):
        return str(value)
    if isinstance(value,float):
        return round(value,14)
    if isinstance(value,dict):
        return {k:stable(v) for k,v in value.items()}
    if isinstance(value,list):
        return [stable(v) for v in value]
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    compressed_roundtrip()
    output=stable({"fixed_mass_endpoints":shell(),"reciprocal_counts":count()})
    data=(json.dumps(output,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("different from independent_results.json")
    else:
        path.write_bytes(data)
    print("2301 independent",sha256(data).hexdigest()[:12])
