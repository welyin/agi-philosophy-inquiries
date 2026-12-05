"""Finite, held heating-setting test using the authors' 2023 MATLAB archive."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
HASH = "1d7baef0e229f99292a39713dee0e1983c3246d317e416307894bb9968db7568"


def elements(data):
    offset = 0
    while offset < len(data):
        word, count = struct.unpack_from("<II", data, offset)
        if word >> 16:
            size, kind = word >> 16, word & 65535
            assert 1 <= size <= 4
            yield kind, data[offset+4:offset+4+size]
            offset += 8
        else:
            yield word, data[offset+8:offset+8+count]
            offset += 8 + (count if word == 15 else ((count+7)//8)*8)
    assert offset == len(data)


def matrix(data):
    fields = iter(elements(data))
    _, flags = next(fields)
    _, dim = next(fields)
    _, name = next(fields)
    shape = struct.unpack("<" + "i" * (len(dim)//4), dim)
    name = name.decode()
    kind = int.from_bytes(flags[:4], "little") & 255
    if kind == 2:
        assert shape == (1, 1)
        _, width = next(fields)
        width = int.from_bytes(width, "little")
        _, names = next(fields)
        keys = [names[i:i+width].split(b"\0")[0].decode() for i in range(0,len(names),width)]
        vals = {}
        for key in keys:
            tag, sub = next(fields)
            assert tag == 14
            _, vals[key] = matrix(sub)
        return name, vals
    tag, value = next(fields)
    types = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4",
             7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}
    return name, np.frombuffer(value, dtype=types[tag]).reshape(shape, order="F")


def read_source(path):
    data = path.read_bytes()
    assert data[126:128] == b"IM" and hashlib.sha256(data).hexdigest() == HASH
    structs = {}
    for t, compressed in elements(data[128:]):
        assert t == 15
        ((tag, inner),) = elements(zlib.decompress(compressed))
        assert tag == 14
        name, structs[name] = matrix(inner)
    return structs


def extract(path):
    src = read_source(path)["C30C"]
    wanted = ["AVG_TMAX", "AVG_TMAX_ERR", "AVG_TAVG", "AVG_D_PHI",
              "AVG_D_PHI_ERR", "AVG_D_TFLUC", "AVG_D_TFLUC_ERR"]
    cols = {}
    for key in wanted:
        a = src[key]
        vals = a.reshape(-1, order="F") if min(a.shape)==1 else a[:,0]
        cols[key] = vals.tolist()
    return {"author_source": "https://zenodo.org/records/7640708", "file": "data.mat",
            "sha256": HASH, "sample": "C30C", "flexural_mode": 1,
            "cold_clamp_K": 295, "fields": cols,
            "rules": "Sort increasing author TMAX, zero-index even goes to damping-only fit; odd to blind noise test. Unweighted ordinary least squares quadratic, no theoretical curves as input."}


def mode_moments(nodes=128):
    # Clamped-free motion: cosh(b) cos(b) = -1, first positive root.
    a,b = 1.8,1.9
    for _ in range(54):
        t=(a+b)/2
        if math.cosh(t)*math.cos(t)+1 > 0:
            a=t
        else:
            b=t
    k=(a+b)/2
    ratio=(math.cosh(k)+math.cos(k))/(math.sinh(k)+math.sin(k))
    u,w=np.polynomial.legendre.leggauss(nodes)
    u=(u+1)/2
    curvature=np.cosh(k*u)+np.cos(k*u)-ratio*(np.sinh(k*u)+np.sin(k*u))
    w=w*curvature**2
    return np.array([np.dot(w,u**j)/sum(w) for j in range(4)])


def analyze(data):
    f = {k:np.array(v) for k,v in data["fields"].items()}
    assert len({len(v) for v in f.values()}) == 1 and all(np.isfinite(v).all() for v in f.values())
    order=np.argsort(f["AVG_TMAX"],kind="stable")
    cold=float(data["cold_clamp_K"])
    h=f["AVG_TMAX"][order]-cold
    phi=f["AVG_D_PHI"][order]
    tf=f["AVG_D_TFLUC"][order]
    sterr=f["AVG_D_TFLUC_ERR"][order]
    avg=f["AVG_TAVG"][order]
    assert np.all(np.diff(h)>0) and np.all(phi>0) and np.all(sterr>0)
    train=np.arange(0,len(h),2)
    test=np.arange(1,len(h),2)
    scale=float(np.max(h[train]))
    assert scale>0
    x=h/scale
    design=np.column_stack([x**j for j in range(3)])
    c=np.linalg.lstsq(design[train],phi[train],rcond=None)[0]
    predicted_loss=design@c
    assert min(predicted_loss)>0
    mu=mode_moments()
    assert np.max(abs(mu-mode_moments(96)))<2e-13
    local=c/mu[:3]
    loc_pts=[min(0.,min(x)),max(x)]
    if local[2]!=0 and loc_pts[0]<-local[1]/(2*local[2])<loc_pts[1]:
        loc_pts.append(-local[1]/(2*local[2]))
    minlocal=float(min(sum(local[j]*z**j for j in range(3)) for z in loc_pts))
    temp=cold+h*((design*mu[1:4])@local)/predicted_loss
    def rmse(t):
        return float(np.sqrt(np.mean((t[test]-tf[test])**2)))
    uniform=cold+mu[1]*h
    out={"source_sha256":HASH,"number_of_heating_settings":len(h),
         "training_matlab_rows":(order[train]+1).tolist(), "heldout_matlab_rows":(order[test]+1).tolist(),
         "mode_curvature_moments":mu.tolist(),"training_scale_tip_minus_clamp_K":scale,
         "quadratic_global_loss_scaled_coefficients":c.tolist(),"minimum_local_loss_window":minlocal,
         "heldout_loss_rms":float(np.sqrt(np.mean((predicted_loss[test]-phi[test])**2))),
         "heldout_noise_rmse_K":{"spatial_inferred":rmse(temp),"uniform_material_loss":rmse(uniform),
                                "whole_rod_arithmetic_temperature":rmse(avg),"all_dissipation_at_clamp":rmse(np.full(len(h),cold))},
         "heldout_noise_mean_signed_prediction_minus_measured_K":float(np.mean(temp[test]-tf[test])),
         "heldout_rows":[{"row":int(order[i]+1),"Ttip_K":float(h[i]+cold),"Tavg_K":float(avg[i]),
                           "Tfluc_K":float(tf[i]),"Tfluc_author_error_K":float(sterr[i]),
                           "Tpred_K":float(temp[i]),"loss_input_observed":float(phi[i]),
                           "loss_pred_from_training":float(predicted_loss[i])} for i in test]}
    # Conditional, deterministic boxes. An affine-fractional prediction with
    # positive denominator achieves both extrema on vertices of this box.
    # Each vertex carries the SAME four loss readings through all three tests.
    errors=f["AVG_D_PHI_ERR"][order][train]
    assert len(train)==4 and np.all(errors>=0)
    corner_predictions=[]
    for mask in range(1<<len(train)):
        signs=np.array([1 if mask & (1<<j) else -1 for j in range(len(train))])
        cc=np.linalg.lstsq(design[train],phi[train]+signs*errors,rcond=None)[0]
        den=design[test]@cc
        assert np.all(den>0)
        num=(design[test]*mu[1:4])@(cc/mu[:3])
        corner_predictions.append(cold+h[test]*num/den)
    lo,hi=np.min(corner_predictions,axis=0),np.max(corner_predictions,axis=0)
    for row,i,low,high in zip(out["heldout_rows"],test,lo,hi):
        row["prediction_if_training_loss_in_author_error_box_K"]=[float(low),float(high)]
        row["gap_from_upper_noise_bar_to_cold_clamp_K"]=float(max(0.,cold-tf[i]-sterr[i]))
        row["distance_between_training_box_and_measured_noise_bar_K"]=float(
            max(0.,low-(tf[i]+sterr[i]),tf[i]-sterr[i]-high))
    # Preserve every total damping as a function of temperature, even outside training.
    # Add opposite, temperature-independent fixed defects with zero curvature-weighted integral.
    if minlocal>0:
        amp=minlocal/max(mu[1],1-mu[1])
        split=2*amp*h*(mu[2]-mu[1]**2)/predicted_loss
        out["positive_equal_damping_alternatives"]={"defect_amplitude":float(amp),
               "split_K_at_hottest_heldout":float(split[test[-1]]),
               "same_global_damping_for_continuum":True}
    return out


def encode(d):
    def clean(y):
        if isinstance(y,dict): return {k:clean(v) for k,v in y.items()}
        if isinstance(y,list): return [clean(x) for x in y]
        return round(y,12) if isinstance(y,float) else y
    return (json.dumps(clean(d),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    p.add_argument("--info",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    path=args.source or HERE/"data.mat"
    if args.info:
        for k,s in read_source(path).items():
            print(k,[(n,a.shape) for n,a in s.items()])
        s=read_source(path)["C30C"]
        print({k:v.ravel(order="F")[:8] for k,v in s.items() if k in ("AVG_TAVG","AVG_TMAX","AVG_D_PHI","AVG_D_TFLUC")})
    else:
        data=extract(path)
        written=encode(data)
        base=analyze(data)
        alt=analyze(dict(data,cold_clamp_K=300))
        f=data["fields"]
        base["temperature_profile_intercept_sensitivity"]={
            "two_Tavg_minus_Tmax_K":(2*np.array(f["AVG_TAVG"])-np.array(f["AVG_TMAX"])).tolist(),
            "predictions_if_profile_intercept_300_K_observations_unchanged":[r["Tpred_K"] for r in alt["heldout_rows"]],
            "rms_at_300_K":alt["heldout_noise_rmse_K"]["spatial_inferred"]}
        result=encode(base)
        for fn,content in (("inputs.json",written),("results.json",result)):
            if args.write:(HERE/fn).write_bytes(content)
            if args.check:assert (HERE/fn).read_bytes()==content
        print(hashlib.sha256(result).hexdigest()[:12])
