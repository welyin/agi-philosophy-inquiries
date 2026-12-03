"""Check what the published cluster stabilizers imply with their distinct heralds."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def tensor(*ops):
    result = np.ones((1,1))
    for op in ops:
        result = np.kron(result,op)
    return result


def result():
    ident=np.eye(2)
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    h=(x+z)/np.sqrt(2)
    first=tensor(z,x,z,ident)
    second=tensor(ident,z,x,z)
    held=tensor(z,y,y,z)
    assert np.allclose(first@second,held) and np.allclose(second@first,held)
    p=(np.eye(16)+first)@(np.eye(16)+second)/4
    bell=np.array([1,0,0,1])/np.sqrt(2)
    decoded=np.zeros_like(p)
    for a,b in itertools.product(range(2), repeat=2):
        # Outer Z bits a,b. Correct phase flips, then change basis on site 3.
        corr=tensor(z if a else ident, h@(z if b else ident))
        load=np.zeros((4,16))
        for j in range(4):
            load[j,8*a+2*j+b]=1
        kraus=corr@load
        decoded+=kraus.T@np.outer(bell,bell)@kraus
    assert np.allclose(p,decoded) and np.allclose(p@p,p)

    marginal=F(9,10)  # A floor for printed point estimates, not a confidence limit.
    efficiency_example=F(4318,10000)
    q=efficiency_example
    salvaged=1-(1-marginal)/q
    lower_product=2*salvaged-1
    lower_bell=salvaged
    # Saturating weights for the two commuting syndromes on a fourfold sample.
    weights=[(lower_bell,1,1),((1-salvaged)/2,-1,1),((1-salvaged)/2,1,-1)]
    assert sum(w for w,_,_ in weights)==1
    assert sum(w*a*b for w,a,b in weights)==lower_product
    assert sum(w for w,a,b in weights if a==1 and b==1)==lower_bell
    # Positive physical completion: accept nonoverlapping triple-only runs, each perfect on its own test.
    assert q*salvaged+(1-q)==marginal

    # A low-overlap example with the exact same 0.91 marginal on both settings.
    low_q=F(3,20)
    triple=F(91,100)
    on_four=1-(1-triple)/low_q
    assert on_four==F(2,5)
    # Same fourfold state: mixture of product states polarized in X, Z and maximally mixed.
    sep_weights=[on_four,on_four,1-2*on_four]
    assert min(sep_weights)>=0 and sum(sep_weights)==1
    product=0 # XX- and ZZ-polarized product states and I/4 have <YY>=0.
    sep_bell=(1+2*on_four)/4
    assert sep_bell< F(1,2) and low_q*on_four+1-low_q==triple
    f12=F(56,100)
    err=F(4,100)
    raw_count=151
    hours=7
    def number(v):
        return round(float(v),9)
    return {
      "sources":{"paper":"10.1038/s41586-022-04987-5","declared_archive":"10.5281/zenodo.6598546",
                 "file_level_Zenodo_counts_used":False,"observed_fields":"published textual aggregates"},
      "published":{"allocated_early_stabilizer":0.9613,"allocated_early_error":0.0009,
                   "mean_subsequent_stabilizers":0.92,"mean_subsequent_error":0.01,
                   "individual_reported_point_estimates_above":float(marginal),
                   "twelvefold_cluster_fidelity_lower_estimate":float(f12),
                   "its_reported_standard_error":float(err),"GHZ_rate_run_14_clicks":raw_count,
                   "GHZ_elapsed_hours":hours,"GHZ_rate_count_per_hour":number(F(raw_count,hours))},
      "all_twelve_coincidences":{"ZYYZ_lower_using_central_estimate":number(2*f12-1),
          "ZYYZ_lower_if_lower_estimate_shifted_down_one_reported_error":number(2*(f12-err)-1),
          "localized_pair_fidelity_lower_using_central_estimate":float(f12)},
      "prospective_fourfold":{"required_equal_overlap_for_positive_ZYYZ_strictly_above":0.2,
          "assumed_two_independently_verified_overlap_floors":number(q),
          "true_ZYYZ_lower_at_printed_point_floor":number(lower_product),
          "Bell_after_outer_Z_and_corrections_lower":number(lower_bell)},
      "separable_fourfold_example":{"triple_stabilizer_means_both":float(triple),
          "each_conditional_fourfold_in_triple":float(low_q),
          "each_fourfold_stabilizer":number(on_four),"fourfold_ZYYZ":product,
          "decoded_Bell_fidelity":number(sep_bell),"product_ensemble_XX_ZZ_mixed":list(map(number,sep_weights))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(result(),ensure_ascii=False,indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes().replace(b"\r\n",b"\n")!=payload:
            raise SystemExit("Stored independent results differ")
    else:
        target.write_bytes(payload)
    print("2159 independent PASS",hashlib.sha256(payload).hexdigest()[:12])
