"""Exact multi-cycle HS-norm certificate on two actual energy cells."""

import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
PAIRS = (0,1,4)
K = 8


def integer_form(a):
    den = math.lcm(*(F(v).denominator for v in a.flat))
    b = np.asarray(a*den, dtype=np.int64)
    assert np.array_equal(b, a*den)
    return b, den


def build_sector(t, gram, up, down):
    # Coordinates are actual valence bonds and specific thermal bit words.
    labels = [(s,w) for s in range(7) for w in itertools.product(range(2), repeat=2)
              if int(s>=2)+sum(w)==t]
    d = len(labels)
    metric = np.array([[gram[x,y] if a==b else 0 for y,b in labels]
                       for x,a in labels],dtype=object)
    ts = []
    for j in (0,1):
        for i in PAIRS:
            h = np.zeros((d,d),dtype=object)
            for col,(s,word) in enumerate(labels):
                for row,(end,after) in enumerate(labels):
                    if after[j]==word[j] or after[1-j]!=word[1-j]:
                        continue
                    h[row,col] = (up[i] if word[j] else down[i])[end,s]
            assert np.array_equal(metric@h,h.T@metric)
            assert np.array_equal(h@h@h,h)
            ts.append(h)
    return labels, metric, ts


def deal(left,right):
    a = np.eye(len(left), dtype=int)-left@left
    b = np.eye(len(right), dtype=int)-right@right
    return np.kron(a,b.T)+F(1,2)*(np.kron(left@left,(right@right).T)+np.kron(left,right.T))


def integer_sweep(deals, reverse=False):
    d = len(deals[0][0])
    result, den = np.eye(d,dtype=np.int64), 1
    for a,q in (reversed(deals) if reverse else deals):
        # Prove that the exact product fits signed int64 before taking it.
        assert d*int(np.max(np.abs(a)))*int(np.max(np.abs(result))) < 2**62
        result = a@result
        den *= q
    return result, den


def numerical_norm(channel, gl, gr, stationary):
    metric = np.kron(gl, np.linalg.inv(gr).T)
    c = np.linalg.cholesky(metric).T
    c_inv = np.linalg.inv(c)
    s = c @ channel @ c_inv
    sv = np.linalg.svd(s,compute_uv=False)
    if stationary:
        np.testing.assert_allclose(sv[0],1,atol=2e-11)
    return float(sv[int(stationary)])


def block(left, right, same):
    labels,gl,ls = left
    _,gr,rs = right
    steps = [integer_form(deal(l,r)) for l,r in zip(ls,rs)]
    product,den = integer_sweep(steps)
    reverse,den2 = integer_sweep(steps,True)
    assert den2==den
    # Time-reversed projections implement the HS adjoint in the physical metric.
    # Use arbitrary-size integers for the matrix powers and all trace products.
    fwd = np.linalg.matrix_power(product.astype(object),K)
    bwd = np.linalg.matrix_power(reverse.astype(object),K)
    fro_sq = F(int(np.sum(bwd.T*fwd)), den**(2*K))-int(same)
    assert 0 < fro_sq < 1
    singular = numerical_norm(np.asarray(product,dtype=float)/den,
                              np.asarray(gl,dtype=float),np.asarray(gr,dtype=float),same)
    return {"operators":len(product),"one_sweep_numeric_norm":round(singular,10),
            "eight_sweep_Frobenius_squared":str(fro_sq),
            "eight_sweep_HS_norm_upper":round(math.sqrt(float(fro_sq)),10)}


def calculate():
    old=runpy.run_path(str(STAGE/"2044/check.py"))
    gram,dual,up=old["exact_contact_matrices"]()
    down=[dual@a.T@gram for a in up]
    sec=[build_sector(t,gram,up,down) for t in range(4)]
    assert [len(s[0]) for s in sec]==[2,9,12,5]
    assert all(not np.any(m) for t in (0,3) for m in sec[t][2])
    # A real second insertion followed by a no-return at the first address
    # prepares a dark shape with probability 3/4 for ANY original shape.
    projected = (np.eye(7,dtype=int)-up[0]@down[0])@up[1]
    assert np.array_equal(projected.T@gram@projected,
                          F(3,4)*np.diag([1,1,0,0,0,0,0])@gram)
    shape = np.asarray(projected[:,0],dtype=float)
    shape /= math.sqrt(float(shape@np.asarray(gram,dtype=float)@shape))
    words,metric,acts=sec[2]
    rails=np.array([[shape[s] if w==hot else 0. for s,w in words]
                    for hot in ((1,0),(0,1))]).T
    np.testing.assert_allclose(rails.T@np.asarray(metric,dtype=float)@rails,np.eye(2))
    np.testing.assert_allclose(np.asarray(acts[0],dtype=float)@rails,0,atol=1e-12)
    half=(np.eye(2)-1j*np.array([[0,1],[1,0]]))/math.sqrt(2)
    prepared=half[:,[0]]@half[:,[0]].conj().T
    compare=[(half.conj().T@a@half)[0,0].real for a in
             (prepared,np.diag(np.diag(prepared)))]
    np.testing.assert_allclose(compare,[1,.5])
    blocks={}
    for l,r in ((1,1),(1,2),(2,2)):
        blocks[str(l)+str(r)] = block(sec[l],sec[r],l==r)
    fractions=[F(info["eight_sweep_Frobenius_squared"]) for info in blocks.values()]
    bound=F(math.isqrt(max(fractions).numerator*10000//max(fractions).denominator)+1,100)
    assert all(f<bound**2 for f in fractions)
    d=21
    batches=next(n for n in range(1,1000) if F(d,2)*bound**n<=F(1,1000))
    return {"two_cell_dimensions_by_total_count":[len(s[0]) for s in sec],
            "unchanged_endpoint_dimension":7, "sweep_cell_then_leg_order_one_based":[[j,i+1] for j in (1,2) for i in PAIRS],
            "sweeps_per_block":K,"operator_blocks":blocks,
            "proved_uniform_eight_sweep_contraction":str(bound),
            "sweeps_for_full_21_dim_partner_half_distance_1e_minus3":K*batches,
            "binary_choices_for_budget":2*6*K*batches,
            "mean_and_max_full_contact_counts":[9*K*batches,18*K*batches],
            "limit_six_given_known_single_hot_cell_for_four_then_six":["5/9","5/6"],
            "endpoint_four_six_cat_full_vs_measured_visibility":[1,0],
            "coherent_dark_source_early_holdout":{"dark_filter_success":"3/4",
                "one_hot_stock_inverse_exchange_return_with_or_without_explicit_dephasing":[.5,1.]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    blob=json.dumps(out,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_bytes())==out
    else:
        with target.open("w",encoding="utf-8",newline="\n") as f:
            f.write(blob)
    print(hashlib.sha256(blob.encode()).hexdigest()[:12])
