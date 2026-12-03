"""Two real accepted transactions, hidden return addresses and two enclosure records."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def exact(value):
    return {"fraction":str(value), "decimal":float(f"{float(value):.12g}")}


def direction_readout(addresses, block, step):
    table = Counter((i//block, ((i+step)%addresses)//block) for i in range(addresses))
    return [[F(table[a,b],addresses) for b in range(3)] for a in range(3)]


def test_words(length):
    # Every possible intersection of a fixed enclosure with one 3-cycle.
    for mask in itertools.product((0,1), repeat=3):
        plus = Counter(tuple(mask[(i+t)%3] for t in range(length+1)) for i in range(3))
        minus = Counter(tuple(mask[(i-t)%3] for t in range(length+1)) for i in range(3))
        assert plus == minus
        assert any(all(mask[(s-i)%3] == mask[i] for i in range(3)) for s in range(3))
    return 8


def verify_mass_mimic(n, stride):
    # Additional baseline of one neutral movable mass per site in both installations.
    # Reverse-oriented excitation plus one co-located ballast transfer reproduces every
    # forward-oriented endpoint mass. This checks complete-site populations, not trajectories.
    for i in range(n):
        j, k = (i+stride)%n, (i-stride)%n
        path_plus = [1+int(s==j) for s in range(n)]
        ballast = [1-int(s==k)+int(s==j) for s in range(n)]
        assert min(ballast) >= 0 and sum(ballast) == n
        assert path_plus == [b+int(s==k) for s,b in enumerate(ballast)]


def run():
    d = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/d["stock_input"]).read_bytes())
    labels = json.loads((HERE/d["energy_input"]).read_bytes())
    parent_ground, parent_high = old["parent_ground_excited"]
    n = parent_ground+parent_high
    assert parent_high == 1 and d["parent_regions"] == 3 and n%3 == 0
    block = n//3
    a = old["child_A_empty_highplus_highminus_lowplus_lowminus"]
    b = old["child_B_empty_highplus_highminus_lowplus_lowminus"]
    i,j = old["routes_A_and_B_local_indices"][d["route_index"]]
    t = F(str(old["calibrated_equal_transition_probability"]))
    fwd = t*F(1,n)*F(a[0],sum(a))*F(b[0],sum(b))
    ret = t*F(a[i]+1,sum(a))*F(b[j]+1,sum(b))
    accepted = fwd*ret
    tables = {}
    signals = {}
    for name,step in (("same",0),("clockwise",block),("reversed",-block),("fresh",None)):
        joint = ([[F(1,9)]*3 for _ in range(3)] if step is None else direction_readout(n,block,step))
        assert all(sum(row)==F(1,3) for row in joint)
        assert all(sum(row[col] for row in joint)==F(1,3) for col in range(3))
        tables[name]=[[str(x) for x in row] for row in joint]
        signed = joint[0][1]-joint[1][0]
        signals[name] = {"conditional":exact(signed),"all_ready":exact(accepted*signed),
                         "same_zone_00_both_occupied":exact(joint[0][0])}
    for mask in itertools.product((0,1), repeat=3):
        def one_cut(m):
            return Counter({(x,y):sum(F(tables[m][i][j]) for i in range(3) for j in range(3)
                                      if (mask[i],mask[j])==(x,y))
                            for x,y in itertools.product((0,1),repeat=2)})
        assert one_cut("clockwise") == one_cut("reversed")
    tests = test_words(d["one_surface_word_test_rounds"])
    verify_mass_mimic(n,block)
    energy_quanta = sum(labels["conserved_child_energy_high_low"])
    mass = energy_quanta*d["Planck_J_s"]*d["illustrative_frequency_Hz"]/d["c_m_s"]**2
    acceleration = d["Newton_G_m3_kg_s2"]*mass/d["illustrative_radius_m"]**2
    return {"first_given_route":exact(fwd), "return_given_first_and_same_route":exact(ret),
            "all_ready_same_route_pair":exact(accepted),
            "all_ready_if_both_uniform_routes_preselected_pair":exact(accepted*F(1,16)),
            "region_joint_given_both":tables,"directed":signals,
            "unseen_current_dimensions":{"3_regions":1,"129_sites":(n-1)*(n-2)//2},
            "binary_masks_verified_per_orbit":tests, "cycles":block,
            "mass_mimic_all_initials":n, "positive_mass_kg":float(f"{mass:.12g}"),
            "area_averaged_radial_acceleration_m_s2":float(f"{acceleration:.12g}"),
            "normalized_error_for_sign_sufficient":(math.sqrt(F(5,3))-1)/2}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    content=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        if out.read_bytes()!=content:
            raise SystemExit("2256 results differ")
    else:
        out.write_bytes(content)
    print("2256",hashlib.sha256(content).hexdigest()[:12])

