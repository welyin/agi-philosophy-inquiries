"""Compare blind readout windows in deposited mechanical number spectra."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def local_contrast(freq, centre, core_length, step):
    mid = int(np.argmin(abs(freq-centre)))
    core = np.arange(mid-core_length//2,mid+core_length//2+1)
    weight = np.zeros_like(freq)
    weight[core] = 1/len(core)
    weight[core-step] = weight[core+step] = -1/(2*len(core))
    assert np.isclose(weight.sum(),0) and np.isclose(weight@freq,0)
    return weight


def interval(weight, lo, hi):
    plus, minus = np.maximum(weight,0),np.minimum(weight,0)
    return plus@lo+minus@hi,plus@hi+minus@lo


def rectangle(det_bounds):
    return list(itertools.product(*det_bounds))


def minimum_det(left, right):
    return min(a*d-b*c for a,b in rectangle(left) for c,d in rectangle(right))


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    for name,expected in cfg["md5"].items():
        assert hashlib.md5((HERE/name).read_bytes()).hexdigest()==expected
    table = np.loadtxt(HERE/"number_splitting_data.csv",delimiter=",",skiprows=1)
    table = table.reshape(-1,7,4)
    f = table[:,0,0]
    assert np.allclose(table[:,:,0],f[:,None]) and np.allclose(np.diff(f),20)
    values, lower, upper = (table[:,:,j] for j in [1,2,3])
    assert np.all(lower<=values) and np.all(values<=upper)
    weights = [local_contrast(f,k,cfg["centre_points"],cfg["wing_shift_grid_steps"])
               for k in cfg["centres_kHz"]]
    assert not np.any((weights[0]!=0)&(weights[1]!=0))
    a,b = (w@values for w in weights)
    intervals = [np.array(interval(w,lower,upper)).T for w in weights]
    boxes = np.stack(intervals,axis=1)
    dets = [minimum_det(boxes[0],boxes[k]) for k in range(1,7)]
    left,right = cfg["calibration_counts"]
    predicted = []
    for k in cfg["test_counts"]:
        position = (a[k]-a[left])/(a[right]-a[left])
        p = b[left]+position*(b[right]-b[left])
        predicted.append([k,position,p,b[k],b[k]-p])
    phys = np.loadtxt(HERE/"figure_3_data.csv",delimiter=",",skiprows=1)
    assert np.array_equal(phys[:,0],np.arange(7))
    assert np.all(phys[:,4]<=phys[:,3]) and np.all(phys[:,3]<=phys[:,5])
    assert [k for k,v in enumerate(dets,1) if v>0]==[4,5,6]
    def rounded(arr):
        return np.round(arr,8).tolist()
    return {"frequency_grid_kHz":[float(round(f[0],6)),float(round(f[-1],6)),len(f)],
            "contrast_near_zero":rounded(a),"contrast_near_one":rounded(b),
            "lower_rectangle_determinants_against_zero_checks":rounded(dets),
            "positive_even_under_displayed_point_boxes":[4,5,6],
            "predict_328_window_from_zero_window_counts_2_to_5":rounded(predicted),
            "author_spectral_fit_P1_and_reported_bounds":rounded(phys[:,3:6]),
            "example_unidentified_gain_odds_factor_two":round(2*phys[6,3]/(1+phys[6,3]),8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if path.exists() or args.check:
        if path.read_bytes()!=raw:
            raise ValueError("Deposited spectral-window results differ")
    else:
        with path.open("xb") as fp:
            fp.write(raw)
    print("2385", hashlib.sha256(raw).hexdigest()[:12])
