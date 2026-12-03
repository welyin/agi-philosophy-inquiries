"""Use independent charm and flavour controls; reserve both Belle DK readouts."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return round(float(x), 10)


def interval(row):
    radius = sum(row[1:])
    return row[0]-radius, row[0]+radius


def reduced(x, y):
    return x/(1+x*x+y*y)


def reduced_bounds(xrow, yrow):
    xr, yr = interval(xrow), interval(yrow)
    assert max(map(abs, xr)) < 1
    ys = [*yr, 0.] if yr[0] < 0 < yr[1] else yr
    vals = [reduced(x, y) for x,y in itertools.product(xr,ys)]
    return min(vals), max(vals)


def analyser(c, a, b):
    return 4*c*math.sqrt(a*b)/(a+b)


def analyser_bounds(cs, counts):
    ar, br = interval(counts[:2]), interval(counts[2:])
    slopes = [analyser(1,a,b) for a,b in itertools.product(ar,br)]
    if max(ar[0],br[0]) <= min(ar[1],br[1]):
        slopes.append(2.)
    vals = [c*s for c,s in itertools.product(interval(cs),slopes)]
    return min(vals), max(vals)


def contrast(lo, hi, minus, plus):
    return ((1+lo*plus)*(1+hi*minus))/((1+lo*minus)*(1+hi*plus))


def extrema(f, *intervals):
    vals=[f(*xs) for xs in itertools.product(*intervals)]
    return list(map(rounded,(min(vals),max(vals))))


def odds(asym):
    return (1+asym)/(1-asym)


def cp_only(lo, hi, observed_cp, observed_bins):
    a, b = math.atanh(lo/2), math.atanh(hi/2)
    contraction = math.tanh((b-a)/2)
    def advance(value, coefficient):
        return math.exp(4*math.atanh(coefficient*math.tanh(math.log(value)/4)))
    cap = advance(observed_cp,contraction)
    delta = math.log(observed_cp)/2
    center = -(a+b)/2
    minus, plus = (math.tanh(center+d*delta/2)/2 for d in (1,-1))
    assert math.isclose(contrast(-2,2,minus,plus), observed_cp, rel_tol=1e-12)
    assert math.isclose(contrast(lo,hi,minus,plus),cap,rel_tol=1e-12)
    return {"sharp_contraction":rounded(contraction),
            "maximum_binned_ratio_from_observed_cp_no_B_fit":rounded(cap),
            "minimum_cp_ratio_from_observed_bins_no_B_fit":rounded(advance(observed_bins,1/contraction)),
            "saturating_reduced_minus_plus":list(map(rounded,[minus,plus]))}


def root_test(cfg):
    original = runpy.run_path(str(HERE/cfg["source_check"]))
    leaves, _, _=original["prepared_leaf_pairs"](1)
    pairs=original["block"](leaves,1)
    weight=np.linalg.norm(pairs[:2,:2])**2
    np.testing.assert_allclose(weight,1/4,atol=1e-12)
    flip=np.array([[0,1],[-1,0]])
    singlet=pairs[:2,:2] @ flip.T / math.sqrt(weight)
    effects=[]
    for i,s in zip((3,6),cfg["correlated_charm"]["s_4_and_7"]):
        c=cfg["correlated_charm"]["c_and_total_width"][i][0]
        a,_,b,_=cfg["belle_flavour"]["rows"][i]
        off=math.sqrt(a*b)*complex(c,s)
        effect=np.array([[a,off],[off.conjugate(),b]])/(a+b)
        assert np.linalg.eigvalsh(effect).min()>=0
        effects.append(effect)
    # Each is the click of a separate binary tester. Its complementary effect is I-E.
    def double(first,second):
        v=singlet.ravel()
        return float(np.vdot(v,np.kron(first,second)@v).real)
    first,second=effects
    correct=double(first,second)
    reflected=double(first.conj(),second.conj())
    local_flip=double(first.conj(),second)
    np.testing.assert_allclose(correct,reflected,atol=1e-12)
    assert abs(correct-local_flip)>1e-3
    return {"raw_two_address_weight":rounded(weight),
            "raw_two_clicks_nominal_and_whole_conjugate":rounded(weight*correct),
            "raw_two_clicks_only_first_conjugated":rounded(weight*local_flip)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    c_rows=cfg["correlated_charm"]["c_and_total_width"]
    counts=cfg["belle_flavour"]["rows"]
    ks=[analyser(c[0],r[0],r[2]) for c,r in zip(c_rows,counts)]
    low, high=ks.index(min(ks)),ks.index(max(ks))
    assert (low+1,high+1)==(4,7)
    x,y,xx,yy=cfg["lhcb_B"]["coordinates"]
    um,up=reduced(x[0],y[0]),reduced(xx[0],yy[0])
    mr,pr=reduced_bounds(x,y),reduced_bounds(xx,yy)
    assert min(mr)>max(pr)

    d=cfg["belle_bin_holdout"]["rows"]
    # The fitted charge yields for reflected bins are *summed* before forming the ratio.
    def sum_yield(i,charge):
        pos,neg=d[str(i)],d[str(-i)]
        a=2*charge
        return [pos[a]+neg[a],pos[a+1]+neg[a+1]]
    bm, bp=sum_yield(4,0),sum_yield(4,1)
    hm, hp=sum_yield(7,0),sum_yield(7,1)
    ratio=lambda a,b,c,d: (a/b)*(c/d)
    b_obs=ratio(bp[0],hp[0],hm[0],bm[0])
    a_even=cfg["belle_cp_holdout"]["CP_even_KK"]
    a_odd=cfg["belle_cp_holdout"]["CP_odd_KSpi0"]
    cp_odds=lambda even,odd: odds(even)/odds(odd)
    cp_obs=cp_odds(a_even[0],a_odd[0])
    pred=contrast(ks[low],ks[high],um,up)
    cp_pred=contrast(-2,2,um,up)
    assert 1<pred<cp_pred and 1<cp_obs<b_obs
    kb=(analyser_bounds(c_rows[low],counts[low]),analyser_bounds(c_rows[high],counts[high]))
    phase=math.degrees(np.angle(complex(xx[0],yy[0])/complex(x[0],y[0])))/2 % 180
    return {"source":root_test(cfg),"bin_coefficients":list(map(rounded,ks)),
            "reduced_minus_plus":list(map(rounded,[um,up])),
            "cartesian_central_angle_mod_180_and_reflection":list(map(rounded,[phase,(-phase)%180])),
            "matched_bin_ratio":{"calibration":rounded(pred),"Belle_observed":rounded(b_obs),
                       "training_marginal_box":extrema(contrast,*kb,mr,pr),
                       "Belle_fit_yields_marginal_box":extrema(ratio,*map(interval,(bp,hp,hm,bm)))},
            "cp_eigenstate_ratio":{"calibration":rounded(cp_pred),"Belle_BelleII_observed":rounded(cp_obs),
                       "training_marginal_box":extrema(contrast,(-2,-2),(2,2),mr,pr),
                       "Belle_asymmetries_marginal_box":extrema(cp_odds,interval(a_even),interval(a_odd))},
            "cp_only_bound_with_central_charm_controls":cp_only(ks[low],ks[high],cp_obs,b_obs),
            "empirical_log_bin_to_extreme_ratio":rounded(math.log(b_obs/cp_obs))}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    payload=json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_bytes())
    else:
        path.write_text(payload,encoding="utf8")
    print("2026",hashlib.sha256(payload.encode()).hexdigest()[:12])
