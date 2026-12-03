"""Read two measured torsion tables and test what their spatial loss moments determine."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
BATH_K = 295.0
MAT_SHA = "1d7baef0e229f99292a39713dee0e1983c3246d317e416307894bb9968db7568"


def tag(buf, offset, compressed_outer=False):
    word, size = struct.unpack_from("<II", buf, offset)
    small = word >> 16
    if small:
        return word & 0xffff, buf[offset+4:offset+4+small], offset+8
    end = offset+8+size
    advance = end if compressed_outer and word == 15 else (end+7)//8*8
    return word, buf[offset+8:end], advance


def entries(buf):
    offset = 0
    while offset < len(buf):
        kind, data, offset = tag(buf, offset)
        yield kind, data


def read_samples():
    raw = (HERE / "data.mat").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MAT_SHA and raw[126:128] == b"IM"
    requested = {"AVG_TMAX", "AVG_T_TFLUC", "AVG_T_PHI"}
    dtype_map = {1:"i1",2:"u1",3:"<i2",4:"<u2",5:"<i4",6:"<u4",7:"<f4",9:"<f8",12:"<i8",13:"<u8"}
    offset, out = 128, {}
    while offset < len(raw):
        kind, data, offset = tag(raw, offset, compressed_outer=True)
        if kind == 15:
            kind, data, _ = tag(zlib.decompress(data), 0)
        assert kind == 14
        fields = iter(entries(data))
        next(fields)  # flags
        next(fields)  # struct shape
        name = next(fields)[1].decode("ascii")
        if name not in ("C30","C30C"):
            continue
        length = struct.unpack("<i", next(fields)[1])[0]
        names = next(fields)[1]
        out[name] = {}
        for i in range(0, len(names), length):
            field = names[i:i+length].split(b"\0")[0].decode("ascii")
            matrix_kind, matrix = next(fields)
            if field not in requested:
                continue
            assert matrix_kind == 14
            content = iter(entries(matrix))
            next(content)
            shape = tuple(np.frombuffer(next(content)[1], dtype="<i4"))
            next(content)
            dtype, values = next(content)
            out[name][field] = np.frombuffer(values, dtype=dtype_map[dtype]).reshape(shape,order="F")
        assert set(out[name]) == requested
    assert set(out) == {"C30","C30C"}
    return out


def moments_at(sample, target):
    t = sample["AVG_TMAX"].ravel()
    loss = sample["AVG_T_PHI"][:,0]
    noise = sample["AVG_T_TFLUC"][:,0]
    good = np.isfinite(t) & np.isfinite(loss) & np.isfinite(noise) & (loss > 0)
    t, loss, noise = t[good], loss[good], noise[good]
    order = np.argsort(t)
    t, loss, noise = t[order], loss[order], noise[order]
    assert np.min(np.diff(t)) > 0
    if not t[0] <= target <= t[-1]:
        return None
    d = np.interp(target,t,loss)
    # Interpolate the extensive loss and the loss-weighted temperature excess separately.
    j = np.interp(target,t,loss*(noise-BATH_K))/(target-BATH_K)
    upper = int(np.searchsorted(t,target,side="left"))
    return d, j, [round(float(t[max(0,upper-1)]),3), round(float(t[upper]),3)]


def evaluate():
    source = read_samples()
    rows = []
    for target in (395,445,495,545,595):
        bare = moments_at(source["C30"],target)
        coated = moments_at(source["C30C"],target)
        if bare is None or coated is None:
            continue
        d0, j0, bracket0 = bare
        d1, j1, bracket1 = coated
        m0, m1 = j0/d0, j1/d1
        row = {"tip_temperature_K": target, "brackets_before_after_K":[bracket0,bracket1],
               "loss_ratio_coated_over_bare": d1/d0, "thermal_moments_before_after": [m0,m1]}
        if 0<m0<1 and 0<m1<1:
            upper = min(d1/d0,j1/j0,(d1-j1)/(d0-j0))
            row["upper_substrate_participation_from_positive_remainder"] = upper
            if upper >= 1 and d1>d0:
                extra = (j1-j0)/(d1-d0)
                row["remaining_thermal_moment_if_participation_one"] = extra
                row["minimum_share_of_remaining_loss_above_midtemperature"] = max(0,2*extra-1)
            row["midspot_slopes_two_indistinguishable_end_heating_models"] = [min(m1,.5), .5*m1]
        rows.append(row)
    assert len(rows) >= 2
    # A scan identifies hat-weighted mass without assuming a uniform local loss.
    x = np.array([0,.18,.48,.7,1.])
    w = np.array([.2,.15,.35,.25,.05])
    spots = np.linspace(0,1,9)
    readings = np.minimum(spots[:,None],x)@w
    width = spots[1]-spots[0]
    hats = (2*readings[1:-1]-readings[:-2]-readings[2:])/width
    expected = np.maximum(0,1-abs(x-spots[1:-1,None])/width) @ w
    np.testing.assert_allclose(hats,expected,atol=3e-15)
    # Under a hot baseline a normalized loss can move as temperature changes.
    # At a uniform base both variants have the same derivative; at a gradient they differ.
    weights = np.array([.5,.5])
    shift = np.array([-.1,.1])
    kernel = np.array([.2,.7])
    baseline = np.array([300.,400.])
    delta = .001
    def derivative(temp):
        plus=(weights+delta*shift)@(temp+delta*kernel)
        minus=(weights-delta*shift)@(temp-delta*kernel)
        return (plus-minus)/(2*delta)
    np.testing.assert_allclose(derivative(np.array([300.,300.])),weights@kernel,atol=1e-9)
    np.testing.assert_allclose(derivative(baseline),weights@kernel+shift@baseline,atol=1e-9)
    def rounded(v):
        if isinstance(v,dict):
            return {k:rounded(y) for k,y in v.items()}
        if isinstance(v,list):
            return [rounded(y) for y in v]
        return round(float(v),8) if isinstance(v,(float,np.floating)) else v
    return rounded({"source_sha256":MAT_SHA,"clamp_reference_K":BATH_K,
                    "torsion_tables":rows,"scan_hat_weights_model":hats.tolist(),
                    "weak_derivative_uniform_and_hot_model":[derivative(np.array([300.,300.])),derivative(baseline)]})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    report=json.dumps(evaluate(),ensure_ascii=False,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if opts.check:
        assert path.read_text(encoding="utf-8") == report
    else:
        path.write_text(report,encoding="utf-8")
    print("2496 independent",hashlib.sha256(report.encode()).hexdigest()[:12])
