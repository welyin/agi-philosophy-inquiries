"""Recompute the Ramsey phases, atom-survival holdouts and pressure conversion."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
PI = math.pi


def check_zip(path, data):
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["source"]["archive_sha256"]:
        raise ValueError("Unregistered source archive")
    with zipfile.ZipFile(path) as archive:
        def table(member):
            return np.loadtxt(io.BytesIO(archive.read(data["source"]["root"] + member)), skiprows=1)
        for scan in data["scans"]:
            rows = table(scan["member"])
            assert np.array_equal(np.unique(rows[:, 0]), scan["bin_densities"])
            for density, values in zip(scan["bin_densities"], scan["bins"]):
                assert np.array_equal(rows[rows[:, 0] == density, 1:].T, values)
        rows = table(data["loss_member"])
        for density, fractions in zip(data["loss_density"], data["loss_fractions"]):
            assert np.array_equal(rows[rows[:, 0] == density, 1:].T,
                                  [data["loss_times_us"], fractions])


def phase(bin_data, effective_us):
    f, y = np.array(bin_data)
    angle = 2 * PI * f * effective_us / 1000
    design = np.column_stack((np.ones_like(f), np.cos(angle), np.sin(angle)))
    c, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ c
    cov = np.linalg.inv(design.T @ design) * (residual @ residual) / (len(f) - 3)
    grad = np.array([0., c[2], -c[1]]) / (c[1]**2 + c[2]**2)
    return -math.atan2(c[2], c[1]), float(grad @ cov @ grad)


def phase_scans(data, pulse):
    records = {}
    for scan in data["scans"]:
        t = scan["time_us"]
        samples = [phase(b, t + 4 * pulse / PI) for b in scan["bins"]]
        ref = samples[data["reference_bin"]]
        bins = {}
        for i in data["clock_bins"]:
            a, var = samples[i]
            delta = math.atan2(math.sin(a-ref[0]), math.cos(a-ref[0]))
            bins[i] = (delta, var + ref[1])
        records.setdefault(t, []).append((scan["field_G"], bins))
    return records


def field_phase(records, t, b, i):
    rows = records[t]
    for (lo, a), (hi, c) in zip(rows[:-1], rows[1:]):
        if lo-1.e-9 <= b <= hi+1.e-9:
            w = (b-lo)/(hi-lo)
            return (1-w)*a[i][0] + w*c[i][0], (1-w)**2*a[i][1] + w*w*c[i][1]
    raise ValueError((t,b))


def evaluate(data):
    b = data["field_G"]
    half = data["field_error_G"]
    scans = phase_scans(data, data["pulse_us"])
    pulse_changes = [phase_scans(data, data["pulse_us"]+v) for v in [-2.,2.]]
    knots = sorted({b-half,b,b+half} | {s["field_G"] for s in data["scans"]
                                         if abs(s["field_G"]-b) < half})
    loss_times = data["loss_times_us"]
    frac = np.array(data["loss_fractions"])
    ref = data["reference_bin"]
    zeta, stat, scale = data["loss_zeta_2013"]
    eta = -math.log1p(-zeta)/4
    ratio = 48*eta/(5*PI*data["s0"])
    trace_factor = 8/(5*PI)
    windows = {}
    for start, end in [(50,100),(60,100),(60,130),(100,130)]:
        reports = []
        for i in data["clock_bins"]:
            def increment(recs, field):
                a, va = field_phase(recs, start, field, i)
                c, vc = field_phase(recs, end, field, i)
                return c-a, math.sqrt(va+vc)
            value, se = increment(scans,b)
            field_values = [increment(scans,k)[0] for k in knots]
            pulse_values = [increment(r,b)[0] for r in pulse_changes]
            hz = value * 1.e6/(2*PI*(end-start))
            row = dict(bin=i,delta_phase_rad=value,fit_only_se_rad=se,
                       field_sensitivity_rad=[min(field_values),max(field_values)],
                       pulse_sensitivity_rad=[min(pulse_values),max(pulse_values)],
                       differential_rate_Hz=hz,trace_per_atom_over_h_Hz=trace_factor*hz)
            if end in loss_times:
                k, l = loss_times.index(start), loss_times.index(end)
                observed = math.log(frac[i,k]/frac[i,l])-math.log(frac[ref,k]/frac[ref,l])
                row.update(leading_loss_logcontrast=ratio*value,imaged_loss_logcontrast=observed)
            reports.append(row)
        windows[f"{start}_{end}"]=reports

    # Gaussian axial profile, initial common temperature. Integrate the rate
    # law in each fluid element and then sum the surviving atoms in the column.
    z, weights = np.polynomial.legendre.leggauss(112)
    z = 9*z
    weights = weights*9*np.exp(-z*z/2)/math.sqrt(2*PI)
    densities = np.array(data["loss_density"])
    cal = data["thermal_cal_bin"]
    therm = {}
    for t in (50,60,100):
        rows = {}
        for exponent in (2+2/data["heating_exponent"],2.0):
            def survival(strength, relative_density):
                return float(weights @ ((1+strength*relative_density**2*np.exp(-z*z))**(-1/exponent)))
            lo,hi=0.,100.
            target = frac[cal,loss_times.index(t)]
            for _ in range(65):
                mid=(lo+hi)/2
                if survival(mid,1)>target:
                    lo=mid
                else:
                    hi=mid
            rows[str(round(exponent,5))] = [dict(bin=i,pred=survival(mid,densities[i]/densities[cal]),
                                          observed=frac[i,loss_times.index(t)]) for i in data["thermal_holdout_bins"]]
        therm[str(t)]=rows
    low, unc = data["eta_negative"]
    return {"data":dict(n_scans=len(data["scans"]),observations=sum(len(y) for s in data["scans"]
                                          for f,y in s["bins"]),sources="Cambridge, independent pulse sequences"),
            "windows":windows,"survival_cross_density":therm,
            "scale":dict(trace_to_clock=trace_factor,pair_only_ratio=.5,
                         relative_span_positive_a=2*trace_factor-1,
                         trace_when_clock_zero_per_C3=2-5*PI/8,
                         efimov_length_ratio=math.exp(PI/data["s0"]),
                         efimov_time_ratio=math.exp(2*PI/data["s0"])),
            "loss":dict(eta_from_thermal=eta,leading_contrast_per_rad=ratio,
                        zeta_if_eta_negative_transfers=-math.expm1(-4*low),
                        zeta_eta_interval=[-math.expm1(-4*x) for x in (low-unc,low+unc)],
                        zeta_thermal_expanded=[(zeta-stat)*(1-scale),(zeta+stat)*(1+scale)])}


def rounded(v):
    if isinstance(v, dict):
        return {k:rounded(a) for k,a in v.items()}
    if isinstance(v,list):
        return [rounded(a) for a in v]
    return round(float(v),9) if isinstance(v,(float,np.floating)) else v


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source-zip",type=Path)
    args=p.parse_args()
    data=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    if args.source_zip:
        check_zip(args.source_zip,data)
    result=rounded(evaluate(data))
    file=ROOT/"results.json"
    if args.check:
        assert result==json.loads(file.read_text(encoding="utf-8")), "results mismatch"
        print("3557 OK")
    else:
        file.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
