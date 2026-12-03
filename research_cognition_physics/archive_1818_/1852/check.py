"""Finite-batch certificates for the original two-port and thermal experiments."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
OUT = HERE/"results.json"


def partitions(n, limit, rows):
    if not n:
        yield ()
    elif rows:
        for first in range(min(limit,n),0,-1):
            for rest in partitions(n-first,first,rows-1):
                yield (first,*rest)


def content(shape):
    n = sum(shape)
    return F(sum(value*(value-2*i+1) for i,value in enumerate(shape,1)),n*(n-1))


def exchange_floor(n,d):
    q,r = divmod(n,d)
    shape = (q+1,)*r + (q,)*(d-r)
    bound = content(shape)
    assert bound == min(content(s) for s in partitions(n,n,d))
    all_pairs = math.comb(n,2)
    same_wedge = q*math.comb(d,2)+math.comb(r,2)
    assert bound == (F(all_pairs-same_wedge,d)-same_wedge)/all_pairs
    return bound


def direct_spectrum(n,d):
    # The balanced colour orbit explicitly contains the tensor product of column wedges.
    q,r = divmod(n,d)
    word = tuple(j for j in range(d) for _ in range(q+int(j<r)))
    orbit = sorted(set(permutations(word)))
    index = {w:i for i,w in enumerate(orbit)}
    op = np.zeros((len(orbit),len(orbit)))
    for i,j in combinations(range(n),2):
        for col,w in enumerate(orbit):
            v = list(w)
            v[i],v[j]=v[j],v[i]
            op[index[tuple(v)],col] += 1/math.comb(n,2)
    minimum = np.linalg.eigvalsh(op)[0]
    np.testing.assert_allclose(minimum,float(exchange_floor(n,d)),atol=2e-13)
    return len(orbit)


def sampler(n):
    birth = runpy.run_path(str(HERE/CFG["old_birth"]))
    _,kraus = birth["original"]()
    pairs = list(combinations(range(n),2))
    bits = (len(pairs)-1).bit_length()
    labels = np.zeros(len(pairs))
    for word in product(range(2),repeat=bits):
        mat = np.eye(2,dtype=complex)
        for b in word:
            mat = kraus[b]@mat
        prob = 2.**(-bits)
        np.testing.assert_allclose(mat.conj().T@mat,np.eye(2)*prob,atol=2e-13)
        ix = int("".join(map(str,word)),2)
        if ix<len(pairs):
            labels[ix]+=prob
    np.testing.assert_allclose(labels/labels.sum(),np.ones(len(pairs))/len(pairs))
    return float(bits/labels.sum())


def fmt(x):
    return round(float(x),12)


def run():
    n = CFG["batch"]
    modes = CFG["captured_single_particle_modes"]
    packet_dim = math.comb(modes+2,3)
    stat = runpy.run_path(str(HERE/CFG["old_statistics"]))
    old = stat["run"]()
    oldmeter = runpy.run_path(str(HERE/CFG["old_calorimeter"]))
    meter = oldmeter["run"]()
    b = np.array(old["light"]["iid_uniform_internal"])
    # k odd is the entire antisymmetric two-packet subspace of the maximally mixed input.
    wedge_odd_nonmultiple = (b[1]+b[5])/b[1::2].sum()
    np.testing.assert_allclose(wedge_odd_nonmultiple,5/8,atol=1e-10)
    cal = np.array(meter["thermal_columns_by_k"])[1]
    np.testing.assert_allclose(cal, -.2+.525*(np.arange(7)%3!=0))
    cases = {}
    for m in CFG["other_batch_examples"]:
        c = exchange_floor(m,packet_dim)
        heavy = exchange_floor(m,modes)
        cases[str(m)] = {"light_min_mean_swap":str(c),"heavy_max_mean_parity":str(-heavy),
                         "light_min_two_shell_certificate":str(F(3,16)*(1+c))}
    small_matrices = {str(m):direct_spectrum(m,packet_dim) for m in (4,5,6)}
    def pairs_floor(inside):
        if inside<2:
            return F(0)
        return F(math.comb(inside,2),math.comb(n,2))*F(3,16)*(1+exchange_floor(inside,packet_dim))
    good = [pairs_floor(m) for m in range(n+1)]
    assert good==[0,0,0,0,0,F(1,16),F(1,8)]
    for m,p in enumerate(good):
        assert p>=F(1,8)-F(n-m,16)
    leak = CFG["mean_uncontained_packet_probability"]
    e = meter["single_read_total_error_over_gap"]
    angle_cost = 6*stat["CFG"]["angle_error_radians"]
    allowed_leak = (1/8-angle_cost-2*e/.525)*8/3
    def performance(eps):
        floor = max(0,1/8-3*eps/8)
        gap = .525*(floor-angle_cost)
        clear = gap-2*e
        return {"middle_ideal":fmt(floor),"heat_gap_before_meter_error":fmt(gap),
                "heat_gap_after_two_error_budgets":fmt(clear),
                "conditional_batches_one_sided_Hoeffding":math.ceil(8*math.log(1/CFG["source_confidence_error"])/clear**2)}
    rate = F(CFG["source_single_qualifying_probability_conditional_example"])
    bank = CFG["source_opportunity_example"]
    return {"packet_dimension":packet_dim,"batch_cases":cases,"orbit_dimensions":small_matrices,
            "wedge4_two_or_four_probability":0,"wedge4_nonmultiple_probability":fmt(wedge_odd_nonmultiple),
            "wedge4_one_third_heat":fmt(-.2+.525*wedge_odd_nonmultiple),
            "random_birth_bits_mean_before_frame_return":fmt(sampler(n)),
            "middle_contributions_given_number_inside":[str(p) for p in good],
            "no_leak":performance(0),"registered_leak":performance(leak),
            "strict_mean_leak_threshold_for_disjoint_thermal_windows":fmt(allowed_leak),
            "batch_fill_lower_bound_if_only_marginals_known":str(max(F(0),(bank*rate-(n-1))/(bank-(n-1))))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    if parser.parse_args().check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("1852 result mismatch")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1852 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
