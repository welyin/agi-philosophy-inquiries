"""Read author's PDF vector markers on request; replay tests from saved coordinates offline."""
import argparse
import hashlib
import io
import json
import math
import statistics
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def vector_rows(source, cfg):
    import pdfplumber

    if source.suffix.lower() == ".pdf":
        data = source.read_bytes()
    else:
        with tarfile.open(source) as archive:
            data = archive.extractfile(cfg["member"]).read()
    assert hashlib.sha256(data).hexdigest() == cfg["figure_sha256"]
    amp, noise, inset = {}, {}, []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        page = pdf.pages[0]
        assert not page.images
        for curve in page.curves:
            x = (curve["x0"] + curve["x1"]) / 2
            y = (curve["top"] + curve["bottom"]) / 2
            w, h = curve["width"], curve["height"]
            color = curve["non_stroking_color"]
            if 963 < x < 1120 and 27 < y < 198 and abs(w-11) < .02 and abs(h-11) < .02:
                inset.append([round(x, 4), round(y, 4)])
            elif abs(w-5.5) < .02 and abs(h-5.5) < .02:
                if x < 530 and y < 242:
                    f = round(100+(x-63)*100/453.5)
                    assert abs(f-(100+(x-63)*100/453.5)) < .03
                    amp.setdefault(color, {})[f] = round(y, 4)
                if 631 < x < 1128:
                    f = round(4*(100+(x-632)*100/495.5))/4
                    assert abs(f-(100+(x-632)*100/495.5)) < .03
                    noise.setdefault(color, {})[f] = round(y, 4)
        # Color order follows the weak-to-strong damping sequence. Different panels
        # use two slightly different orange RGB values; sort by measured hue.
        import colorsys
        order = lambda color: colorsys.rgb_to_hsv(*color)[0]
        aa = [amp[c] for c in sorted(amp,key=order)]
        bb = [noise[c] for c in sorted(noise,key=order)]
        assert [len(s) for s in aa] == [37,37,30,30,30,30,30]
        assert [len(s) for s in bb] == [401]*7 and len(inset) == 7
        freqs = sorted(set.intersection(*(set(d) for d in aa+bb)))
        rows = [[f, [d[f] for d in aa], [d[f] for d in bb]] for f in freqs]
        for item in inset:
            x,y = item
            bars = [l for l in page.lines if abs(l["x0"]-x) < .02
                    and l["width"] < .02 and l["top"] < y < l["bottom"]
                    and l["height"] < 12 and l["stroking_color"] == (0.,0.,0.)]
            assert len(bars) == 1
            item.extend([round(bars[0]["top"],4), round(bars[0]["bottom"],4)])
            spans = [l for l in page.lines if abs(l["top"]-y)<.02 and l["height"]<.02
                     and l["x0"] < x < l["x1"] and l["stroking_color"] == (0.,0.,0.)]
            assert len(spans)==1
            # The red lower cap is clipped at the panel boundary; keep it missing.
            left=spans[0]["x0"]
            item.extend([round(left,4) if left>=963 else None,round(spans[0]["x1"],4)])
        return rows, sorted(inset)


def run(cfg):
    axis = cfg["axis"]
    inv_q = lambda x: 10**(2*(x-axis["inset_x1"])/(axis["inset_x1"]-axis["inset_x0.01"]))
    n_from_y = lambda y: 10**(1+2*(axis["inset_y10"]-y)/(axis["inset_y10"]-axis["inset_y1000"]))
    chi = lambda y: 10**((axis["A_y1"]-y)/(axis["A_y1"]-axis["A_y10"]))
    asd = lambda y: 1e-20*10**(2*(axis["B_y1e-20"]-y)/(axis["B_y1e-20"]-axis["B_y1e-18"]))
    q = [inv_q(v[0]) for v in cfg["inset"]]
    n = [n_from_y(v[1]) for v in cfg["inset"]]
    bands = [[n_from_y(v[3]), n_from_y(v[2])] for v in cfg["inset"]]
    qbands = [[inv_q(v[4]) if v[4] is not None else None,inv_q(v[5])] for v in cfg["inset"]]
    assert abs(n[-1] - cfg["reported_parameters"]["minimum_n"]) < .04
    errors = [[] for _ in range(6)]
    samples = []
    for f, amp, noise in cfg["sweep"]:
        driven = [chi(y) for y in amp]
        random = [asd(y) for y in noise]
        predicted = [random[0]*c/driven[0] for c in driven]
        for j in range(1, 7):
            errors[j-1].append(20*math.log10(random[j]/predicted[j]))
        samples.append({"Hz": f, "strong_predicted_m_per_sqrtHz": predicted[-1],
                        "strong_observed_m_per_sqrtHz": random[-1],
                        "strong_over_prediction_dB": errors[-1][-1]})
    extrema = []
    transfer_by_band = []
    frequencies = [s["Hz"] for s in samples]
    for values in errors:
        extrema.append({"rms_dB": math.sqrt(statistics.mean(v*v for v in values)),
                        "median_dB": statistics.median(values), "max_abs_dB": max(map(abs,values))})
        baseline = statistics.mean(v for f,v in zip(frequencies,values) if f<=110)
        held = [v-baseline for f,v in zip(frequencies,values) if f>110]
        transfer_by_band.append({"calibration_offset_dB":baseline,"held_count":len(held),
                              "held_rms_dB":math.sqrt(statistics.mean(v*v for v in held)),
                              "max_abs_dB":max(map(abs,held))})
    # Fix A and B from the weakest and next-to-strongest conditions. This
    # puts the strongest setting fully outside the calibration interval.
    i,j=0,5
    b=((n[j]+.5)*q[j]-(n[i]+.5)*q[i])/(q[j]**2-q[i]**2)
    a=(n[i]+.5)*q[i]-b*q[i]**2
    n_pred=[a/v+b*v-.5 for v in q]
    witness_q=[q[0],.077,.181,.26,.39,.567,q[-1]]
    witness_n=[4.60/v+6.80*v-.5 for v in witness_q]
    for v,w,(lo,hi),(left,right) in zip(witness_q,witness_n,bands,qbands):
        assert (left is None or v>=left) and v<=right and lo<=w<=hi
    p=cfg["reported_parameters"]
    bare_line=p["bare_Hz"]**2/(p["bare_Q"]*p["trap_Hz"])
    g=p["trap_Hz"]/bare_line
    a0=(p["bare_n_th_prefactor"]*p["bare_Hz"]/p["trap_Hz"]+p["n_ba"]+0.5)/g+g*p["n_imp"]
    b0=g*p["n_imp"]
    pooled=[x for group in errors for x in group]
    return {"frequency_count":len(samples), "actual_predictions":len(pooled),
            "errors_by_increasing_holdout_damping_dB":extrema,
            "pooled_rms_dB":math.sqrt(statistics.mean(e*e for e in pooled)),
            "after_gain_calibration_100_to_110_Hz":transfer_by_band,
            "strongest_transfers":samples,"q_inverse":q,"measured_model_inferred_n":n,
            "printed_vertical_bars_n":bands,"printed_horizontal_bars_inverse_Q":qbands,
            "joint_plot_rectangle_witness":{"a":4.60,"b":6.80,"inverse_Q":witness_q,"n":witness_n},
            "trained_damping_model":{"train_zero_based":[i,j],"a":a,"b":b,"prediction_n":n_pred,
                "strong_holdout_relative_error_percent":(n_pred[-1]/n[-1]-1)*100},
            "independent_flat_noise_benchmark":{"a":a0,"b":b0,"optimum_inverse_Q":math.sqrt(a0/b0),
                "prediction_n":[a0/v+b0*v-.5 for v in q],
                "minimum_n":2*math.sqrt(a0*b0)-.5}}


def rounded(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    return obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inputs=HERE/"inputs.json"
    cfg=json.loads(inputs.read_text(encoding="utf-8"))
    if args.freeze and not args.source:
        parser.error("--freeze requires --source")
    if args.source:
        sweep, inset=vector_rows(args.source,cfg)
        if args.freeze:
            cfg.update(sweep=sweep,inset=inset)
            inputs.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        else:
            assert sweep==cfg["sweep"] and inset==cfg["inset"]
    results=rounded(run(cfg))
    target=HERE/"results.json"
    if args.check:
        assert results==json.loads(target.read_text(encoding="utf-8"))
        print("3877 verified: cross-spectra holdouts and seven damping settings.")
    else:
        target.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
