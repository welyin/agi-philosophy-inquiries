"""Recalculate from published measured columns and the same-sweep 30 MHz instruments."""
import argparse
import hashlib
import json
import math
import statistics as st
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E_CHARGE = 1.602176634e-19


def bath(resistance):
    return 0.06494 + 1561/resistance + 1.918e6/resistance**2


def slope(points, side):
    volt = [row[side] for row in points]
    temp = [bath(row[0]) for row in points]
    v0, t0 = st.mean(volt), st.mean(temp)
    return (sum((v-v0)*(t-t0) for v, t in zip(volt, temp))
            / sum((v-v0)**2 for v in volt))


def thermal(d, lower, upper):
    cal = [a for a in d["calibration_rows"] if lower <= bath(a[0]) <= upper]
    slopes = [slope(cal, side) for side in (1, 2)]
    scans = d["raw_30MHz_scans"]
    sens = d["current_gain_A_per_V"]
    scales = d["thermometer_voltage_gains"]
    delta = E_CHARGE*d["delta_microeV"]*1e-6
    freq = d["frequency_MHz"][0]*1e6
    selected = {}
    for j, bias in enumerate(d["bias_subset_microV"]):
        current = st.mean(row[3+j][0] for row in scans)*sens
        base = bath(st.mean(row[3+j][3] for row in scans))
        temp = [st.mean(bath(row[2]) + slopes[s]*(row[3+j][s+1]-row[s])/scales[s]
                        for row in scans) for s in range(2)]
        powers = [d["nominal_SigmaV_pW_K5"]*1e-12*(t**5-base**5) for t in temp]
        selected[int(bias)] = dict(bath_K=base, temperature_K=temp, trap_power_fW=[p*1e15 for p in powers],
                                   sum_per_cycle_Delta=sum(powers)/(delta*freq), raw_current_pA=current*1e12)
    pairs = []
    for v in (80, 160):
        plus, minus = selected[v], selected[-v]
        jodd = (plus["raw_current_pA"]-minus["raw_current_pA"])*1e-12/(2*E_CHARGE*freq)
        heat = (plus["sum_per_cycle_Delta"]+minus["sum_per_cycle_Delta"])/2
        dc = abs(v*jodd/d["delta_microeV"])
        pairs.append(dict(abs_bias_microV=v, current_odd_per_ef=jodd, heat_mean_Delta=heat,
                          max_dc_Delta=dc, other_mean_Delta=heat-dc,
                          threshold_SigmaV_pW_K5=d["nominal_SigmaV_pW_K5"]*dc/heat,
                          lower_scale_100_non_dc_Delta=heat*100/d["nominal_SigmaV_pW_K5"]-dc))
    return dict(range_K=[lower,upper], calibration_points=len(cal), slopes_K_per_V=slopes,
                selected=selected, pairs=pairs)


def imbalance(r):
    return (r-1)/(r+1)


def rms(xs):
    return math.sqrt(st.mean(x*x for x in xs))


def calculate(d):
    rows = d["publication_measured_rows"]
    assert len(rows) == 201 and all(abs(line[0]-3.2*(i-100)) < 1e-5 for i,line in enumerate(rows))
    analyses = []
    for i, freq in enumerate(d["frequency_MHz"], 1):
        physical, swapped, ratios, total = [], [], [], []
        for k in range(1,101):
            rp, rn = rows[100+k][i], rows[100-k][i]
            physical.append(imbalance(rn)-imbalance(rp))
            swapped.append(imbalance(rn)+imbalance(rp))
            ratios.append(math.log(rn/rp))
            total.append(rows[100-k][4+i]-rows[100+k][4+i])
        rp, rn = rows[125][i],rows[75][i]
        analyses.append(dict(f_MHz=freq, zero_ratio=rows[100][i], signed_pairs=100,
                             fixed_ports_rms=rms(physical), swapped_ports_rms=rms(swapped),
                             gain_independent_log_ratio_rms=rms(ratios),
                             summed_power_rms_Delta_f=rms(total),
                             at_80=[rp,rn,1/rp]))
    report = thermal(d,*d["calibration_range_K"])
    assert all(p["lower_scale_100_non_dc_Delta"] > 0 for p in report["pairs"])
    assert all(r["fixed_ports_rms"] < r["swapped_ports_rms"] for r in analyses)
    variants = []
    for lo,hi in ((0.115,0.16),(0.12,0.17),(0.11,0.19)):
        a = thermal(d,lo,hi)
        variants.append(dict(range_K=[lo,hi],n=a["calibration_points"],
                             other_Delta=[p["other_mean_Delta"] for p in a["pairs"]]))
    return dict(reversal=analyses, raw_30MHz=report, alternative_calibration=variants)


def rounded(obj):
    if isinstance(obj,dict):
        return {str(k):rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    return round(obj,10) if isinstance(obj,float) else obj


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--archive",type=Path,help="Verify the exact author archive and all used members")
    args=parser.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.archive:
        assert hashlib.sha256(args.archive.read_bytes()).hexdigest()==d["zip_sha256"]
        with zipfile.ZipFile(args.archive) as z:
            for name,digest in d["member_sha256"].items():
                assert hashlib.sha256(z.read(d["member_prefix"]+name)).hexdigest()==digest
    content=(json.dumps(rounded(calculate(d)),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=content:
            raise SystemExit("2252 results differ")
    else:
        path.write_bytes(content)
    print("2252",hashlib.sha256(content).hexdigest()[:12])

if __name__=="__main__":
    main()

