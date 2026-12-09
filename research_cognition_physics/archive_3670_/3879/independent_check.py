"""Sensitivity of the two-line comparison to the unsampled optical response."""
import argparse
import bisect
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def survey_caps(source, cfg, common):
    import pdfplumber
    with tarfile.open(source) as tar:
        raw = tar.extractfile(cfg["source_figure"]).read()
    assert hashlib.sha256(raw).hexdigest() == cfg["sha256"]
    table = common["observed_frequency_Hz_ratio_phase_rad"]
    cap_lo, cap_hi = cfg["source_error_cap_width_pt"]
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        page = pdf.pages[0]
        assert not page.images
        caps = [line for line in page.lines if cap_lo <= line["width"] <= cap_hi and
                abs(line["height"]) < 1e-8]
        recovered = []
        for label, rows in table.items():
            for f, amp, phase in rows:
                x = common["x10"] + (common["x100"]-common["x10"])*math.log10(f/10)
                for name, xp, yp, scale, value in [
                    ("amplitude", x, common["y_amp_1"], common["dy_amp_per_unit"], amp-1),
                    ("phase", x+common["panel_separation"], common["y_phase_0"],
                     common["dy_phase_per_rad"], phase)
                ]:
                    ends = [line["top"] for line in caps if
                            abs((line["x0"]+line["x1"])/2-xp) <
                            cfg["lockin_source_frequency_tolerance_pt"]]
                    if not ends:
                        continue
                    assert len(ends) == 2, (f, ends)
                    centre = yp-scale*value
                    assert abs(sum(ends)/2-centre) < 0.006
                    recovered.append([label, f, name, round(abs(ends[1]-ends[0])/(2*scale),7)])
        return recovered


def interpolate(samples, target, method):
    xs = [row[0] for row in samples]
    j = bisect.bisect_right(xs, target)
    assert 0 < j < len(xs)
    nodes = samples[j-1:j+1]
    if method == "near_quadratic":
        others = samples[:j-1]+samples[j+1:]
        third = min(others, key=lambda p: (abs(p[0]-target),p[0]))
        nodes = nodes+[third]
    transform = math.log if method == "log_Hz" else float
    z = transform(target)
    zns = [transform(row[0]) for row in nodes]
    weights = [math.prod((z-w)/(v-w) for k,w in enumerate(zns) if k!=h)
               for h,v in enumerate(zns)]
    return [sum(weight*node[col] for node,weight in zip(nodes,weights)) for col in [1,2]]


def analyse(cfg, common):
    data = common["observed_frequency_Hz_ratio_phase_rad"]
    laser = sorted(data["laser"])
    f1, f2 = cfg["retained_figure_centres_Hz"]
    r1,r2 = [[r for r in data["near"] if r[0]==f][0] for f in (f1,f2)]
    methods = {}
    for method in ["linear_Hz","log_Hz","near_quadratic"]:
        a1,p1=interpolate(laser,f1,method)
        a2,p2=interpolate(laser,f2,method)
        errors=[]
        for idx,(f,amp,phase) in enumerate(laser[1:-1], start=1):
            a,p=interpolate(laser[:idx]+laser[idx+1:],f,method)
            errors.append([f,100*(a/amp-1),1000*(p-phase)])
        methods[method] = {
            "two_line_pred_minus_data_percent":100*(r1[1]*a2/(r2[1]*a1)-1),
            "two_line_phase_pred_minus_data_mrad":1000*(p2+r1[2]-p1-r2[2]),
            "optical_loo_n":len(errors),
            "optical_loo_rms_percent":math.sqrt(sum(r[1]**2 for r in errors)/len(errors)),
            "optical_loo_max_abs_error_row_Hz_signed_percent_mrad":max(errors,key=lambda e:abs(e[1])),
        }
    freq=[r[0] for r in laser]
    brackets=[laser[(j:=bisect.bisect_right(freq,f))-1:j+1] for f in [f1,f2]]
    chords=[interpolate(laser,f,"linear_Hz")[0] for f in (f1,f2)]
    paths=[(f-rows[0][0])*(rows[1][0]-f)/2 for rows,f in zip(brackets,[f1,f2])]
    critical=abs(r2[1]*chords[0]-r1[1]*chords[1])/(r2[1]*paths[0]+r1[1]*paths[1])
    # Extremes of data compatibility under monotonicity on each optical bracket.
    opt1=sorted(r[1] for r in brackets[0])
    opt2=sorted(r[1] for r in brackets[1])
    box=[100*(r1[1]*b/(r2[1]*a)-1) for a,b in [(opt1[1],opt2[0]),(opt1[0],opt2[1])]]
    best=1+box[1]/100
    root=1/math.sqrt(best)
    overshoot=(r2[1]*opt1[0]-r1[1]*opt2[1])/(r1[1]+r2[1])
    curvature_rows=[]
    for left,mid,right in zip(laser,laser[1:],laser[2:]):
        d1=(mid[1]-left[1])/(mid[0]-left[0])
        d2=(right[1]-mid[1])/(right[0]-mid[0])
        curvature_rows.append([left[0],right[0],abs(2*(d2-d1)/(right[0]-left[0]))])
    return {"two_line_frequency_Hz":[f1,f2], "optical_brackets":brackets,
            "sensitivity":methods, "monotone_bracket_error_percent":box,
            "minimal_two_bracket_optical_amplitude_overshoot":overshoot,
            "critical_each_of_four_endpoint_relative_halfwidth_percent":100*(root-1)/(root+1),
            "curvature_threshold_per_Hz2":critical,"linear_error_factors_Hz2":paths,
            "largest_optically_required_curvature":[*max(curvature_rows,key=lambda row:row[2])],
            "curvatures_across_target_brackets":[row for row in curvature_rows
                    if any(row[0]<f<row[1] for f in (f1,f2))]}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(close(u,v) for u,v in zip(x,y))
    if isinstance(x,float):
        return math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-12)
    return x==y


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--write",action="store_true")
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    common=json.loads((HERE/cfg["centres"]).read_text(encoding="utf8"))
    assert common["figure_sha256"]==cfg["sha256"]
    results=analyse(cfg,common)
    cap_data=cfg["readable_caps_label_Hz_channel_halfwidth"]
    if args.source:
        assert close(survey_caps(args.source,cfg,common),cap_data)
    results["readable_caps_count"]=len(cap_data)
    results["caps_on_two_ncal_lines"]=[r for r in cap_data if r[0]=="near" and
                                        r[1] in cfg["retained_figure_centres_Hz"]]
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    else:
        assert close(results,json.loads(out.read_text(encoding="utf8")))
        print("3879 independent OK")
