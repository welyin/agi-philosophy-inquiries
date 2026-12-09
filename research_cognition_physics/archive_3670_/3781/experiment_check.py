"""Nakamura 2020: calibrate an integer AB reader and check cross-filling transfer."""
import argparse
import cmath
import csv
import gzip
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def raw_excerpt(folder, settings):
    tables = {}
    for n, digest in settings["raw_sha256"].items():
        data = (folder / (n + ".csv")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        tables[n] = list(csv.reader(data.decode("utf-8-sig").splitlines()))
    def trace(number, col, first, step):
        vals = [[float(r[col]),float(r[col+1])] for r in tables[number][first:]
                if r[col].strip() and r[col+1].strip()]
        return vals[::step]
    def mapdata(number, first):
        rows = tables[number]
        b = [float(v) for v in rows[first][1:] if v.strip()]
        extracted = [[float(v) for v in row[:len(b)+1]]
                     for row in rows[first+1:first+119:2]]
        return {"B_T": b, "gate_V_conductance_over_e2h": extracted}
    repeat_first = mapdata("5", 2)
    maps = [mapdata("2", 1),mapdata("5",123)]
    assert maps[0] == repeat_first
    return {"integer_field":trace("9",6,2,1),"integer_gate":trace("7",12,3,2),
            "fractional_gate":trace("7",3,3,4),"maps":maps}


def fit_xy(x,y,period):
    # In-phase/quadrature columns and data projected off {1,x}.
    center = st.mean(x)
    xx = [v-center for v in x]
    x2 = sum(v*v for v in xx)
    def deproject(vals):
        mean = st.fmean(vals)
        slope = sum(a*b for a,b in zip(xx,vals))/x2
        return [v-mean-slope*a for a,v in zip(xx,vals)]
    c = deproject([math.cos(2*math.pi*v/period) for v in xx])
    s = deproject([math.sin(2*math.pi*v/period) for v in xx])
    yy = deproject(y)
    cc,ss,cs = sum(v*v for v in c),sum(v*v for v in s),sum(a*b for a,b in zip(c,s))
    a,b = sum(i*j for i,j in zip(c,yy)),sum(i*j for i,j in zip(s,yy))
    det = cc*ss-cs*cs
    co,si = (a*ss-b*cs)/det,(b*cc-a*cs)/det
    return co*a+si*b, complex(co,-si)


def search(trace, unit, lo, hi, step=.01):
    x = [p[0]*unit for p in trace]
    y = [p[1] for p in trace]
    n = round((hi-lo)/step)
    return max((fit_xy(x,y,lo+i*step)[0],lo+i*step) for i in range(n+1))[1]


def fractional_phase(table, period, window):
    rows = [r for r in table["gate_V_conductance_over_e2h"] if window[0]<=1000*r[0]<=window[1]]
    x = [r[0]*1000 for r in rows]
    fields = table["B_T"]
    phasors = [fit_xy(x,[r[i+1] for r in rows],period)[1] for i in range(len(fields))]
    # Three-step increments overlap. Their median needs no interpretation
    # as an ensemble of statistically independent observations.
    slopes = [cmath.phase(phasors[i+3]*phasors[i].conjugate())/
              (2*math.pi*(fields[i+3]-fields[i])) for i in range(len(fields)-3)]
    advance = -sum(cmath.phase(b*a.conjugate()) for a,b in zip(phasors,phasors[1:]))/(2*math.pi)
    return 1000/st.median(slopes),advance


def calculate(d, data):
    ib = search(data["integer_field"],1000,6,18)
    iv = search(data["integer_gate"],1,5,13)
    fv = search(data["fractional_gate"],1,5,13)
    diagnostics = []
    windings = []
    for table in data["maps"]:
        phase = {str(g):[fractional_phase(table,g,w) for w in d["gate_windows_mV"]]
                 for g in d["demodulation_gate_mV"]}
        diagnostics.append({g:[item[0] for item in vals] for g,vals in phase.items()})
        span = 1000*abs(table["B_T"][-1]-table["B_T"][0])
        windings.append([[item[1],span/item[1],span/(item[1]-sum(d["published_slips_turns"]))]
                         for item in phase["8.5"]])
    fb = [st.median(sets["8.5"]) for sets in diagnostics]
    phi = d["constants"]["h_Js"]/d["constants"]["e_C"]
    q = d["fractional_charge_model"]
    b1,bf = d["integer_gate_field_T"],d["fractional_gate_field_T"]
    area = phi/(ib*1e-3)
    jump,spread = d["published_summary_abs_turns"]
    signed_equiv = -jump*phi/(q*bf)
    expanded = (1-jump)*phi/(q*bf)
    gate_prediction = b1*iv/(bf*q)
    return {"integer_B_period_mT":ib,"integer_gate_period_mV":iv,"fractional_gate_period_mV":fv,
            "independent_central_gate_prediction_mV":gate_prediction,
            "conditional_charge_from_gate_period":b1*iv/(bf*fv),
            "effective_integer_area_um2":area*1e12,
            "fixed_area_fractional_B_prediction_mT":ib/q,
            "local_fractional_B_mT_by_gate_reference_and_window":diagnostics,
            "gate_window_total_cycles_net_period_mT_and_period_if_four_jumps_crossed":windings,
            "local_fractional_B_mT_primary_and_repeat":fb,
            "conditional_charge_from_individual_B_periods":[ib/v for v in fb],
            "inferred_fractional_field_effective_area_ratios_if_q_is_one_third":[ib/(v*q) for v in fb],
            "inferred_fractional_gate_area_derivative_ratio_if_q_is_one_third":gate_prediction/fv,
            "published_four_slips_unweighted_mean":st.mean(d["published_slips_turns"]),
            "published_four_slips_sample_SD":st.stdev(d["published_slips_turns"]),
            "area_only_equivalent_jump_nm2":signed_equiv*1e18,
            "area_only_positive_wrapped_jump_nm2":expanded*1e18,
            "area_equivalent_published_spread_nm2":spread*phi/(q*bf)*1e18,
            "fraction_of_integer_area_at_signed_jump":signed_equiv/area,
            "mean_normal_edge_excursion_nm_if_circular":signed_equiv/(2*math.sqrt(math.pi*area))*1e9,
            "maximum_independent_jump_area_error_nm2_to_beat_half_signal":abs(signed_equiv)*0.5e18,
            "equivalent_gate_jump_mV_if_unchanged_integer_gate_lever":signed_equiv/(phi/(b1*iv)),
            "integer_effective_area_if_q_one_same_fractional_B_period_um2":phi/(fb[0]*1e-3)*1e12}


def tidy(x):
    if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):return [tidy(v) for v in x]
    return float(format(x,".10g")) if isinstance(x,float) else x


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir",type=Path,help="Folder containing 2.csv, 5.csv, 7.csv, 9.csv")
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    cfg = json.loads((ROOT/"experiment_inputs.json").read_text(encoding="utf-8"))
    local = ROOT/"experiment_excerpt.json.gz"
    if args.source_dir:
        excerpt = raw_excerpt(args.source_dir,cfg)
        if not args.check and not local.exists():
            with local.open("xb") as f:
                f.write(gzip.compress(json.dumps(excerpt,separators=(",",":")).encode(),mtime=0))
        else:
            assert excerpt == json.loads(gzip.decompress(local.read_bytes()))
    else:
        excerpt = json.loads(gzip.decompress(local.read_bytes()))
    result = tidy(calculate(cfg,excerpt))
    out = ROOT/"experiment_results.json"
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3781: integer calibration, independent fractional gate and field scans, area/slip ambiguity verified")
    else:
        with out.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
