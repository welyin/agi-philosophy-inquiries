"""Replay the two heat sensors and reciprocal drive of a single YIG/Pt film."""
import argparse
import hashlib
import json
import math
import re
import statistics as st
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = "6719b6665c2fc9cd803e20964d190961a49fab7c08d64debe28d24fa3a0c8eb9"


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def compose(left, right):
    a,b,c,d,e,f = left
    u,v,w,x,y,z = right
    return (a*u+c*v,b*u+d*v,a*w+c*x,b*w+d*x,a*y+c*z+e,b*y+d*z+f)


def extract(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected author figure")
    header = re.search(rb"32 0 obj\s*<</Filter/FlateDecode/Length (\d+)>>stream\r\n",raw)
    tokens = zlib.decompress(raw[header.end():header.end()+int(header[1])]).split(b"BT",1)[0].split()
    transform = (1,0,0,1,0,0)
    color = None
    stack, points, markers = [], [], []
    curves = 0
    for i,op in enumerate(tokens):
        if op == b"q":
            stack.append((transform,color))
        elif op == b"Q":
            transform,color = stack.pop()
        elif op == b"cm":
            transform = compose(transform,map(float,tokens[i-6:i]))
        elif op == b"rg":
            color = tuple(map(float,tokens[i-3:i]))
        elif op in (b"m",b"l",b"c"):
            n = 6 if op==b"c" else 2
            a,b,c,d,e,f = transform
            for x,y in zip(map(float,tokens[i-n:i:2]),map(float,tokens[i-n+1:i:2])):
                points.append((a*x+c*y+e,b*x+d*y+f))
            curves += op==b"c"
        elif op in (b"B*",b"S",b"n",b"f",b"f*",b"B"):
            if op==b"B*" and curves==4 and points:
                xs,ys = zip(*points)
                markers.append((color,(max(xs)+min(xs))/2,(max(ys)+min(ys))/2))
            points = []
            curves = 0
    heat = []
    records = {"+H":[],"-H":[]}
    for color,x,y in markers:
        if color==(1,0,0) and x<300:
            current = 5*round(((x-156.002)*120/(258.718-53.286))/5)
            heat.append([current,round((y-75.374)*140/(234.248-75.374),6)])
        elif x>630 and color in ((1,0.5,0),(0.5,0,1)):
            time = 1100+(x-670.779)*200/(834.936-670.779)
            microwatts = 1540+(y-72.014)*8/(230.406-72.014)
            records["+H" if color==(1,0.5,0) else "-H"].append((time,microwatts))
    assert len(heat)==19 and {k:len(v) for k,v in records.items()}=={"+H":242,"-H":244}
    windows = {}
    for margin in (10,15):
        bins = {}
        for field,rows in records.items():
            bins[field] = []
            for start in (1100,1150,1200,1250):
                vals = [h for t,h in rows if start+margin<=t<start+50-margin]
                bins[field].append([len(vals),round(st.mean(vals),6),round(st.median(vals),6)])
        windows[str(margin)] = bins
    return {"signed_current_mA_heat_difference_mW":sorted(heat),"stable_windows":windows}


def run(d):
    T,uT = d["T_K"]
    R,uR = d["R_thermal_K_W"]
    k,uk = d["seebeck_uV_W"]
    p,up = d["peltier_uW_A"]
    pred = T*k/R
    upred = pred*math.hypot(uT/T,uR/R,uk/k)
    data = dict(d["figure"]["signed_current_mA_heat_difference_mW"])
    base = data[0]
    resistance = ((data[20]+data[-20])/2-base)*1000/20**2
    outer = []
    for i in (25,30,35,40,45):
        center = (data[i]+data[-i])/2
        forecast = base + resistance*i**2/1000
        outer.append([i,round(forecast,6),round(data[-i],6),round(data[i],6),
                      round(center-forecast,6),round((data[i]-data[-i])/2,6)])
    stable = {}
    for label,fields in d["figure"]["stable_windows"].items():
        contrasts = {}
        for field,rows in fields.items():
            # Fig. 3c shows -I, +I, -I, +I after the 1100 s inversion.
            contrasts[field] = (-rows[0][1]+rows[1][1]-rows[2][1]+rows[3][1])/4
        odd_odd = (contrasts["+H"]-contrasts["-H"])/2
        stable[label] = {"signed_current_contrast_at_plusH_uW":round(contrasts["+H"],6),
                         "signed_current_contrast_at_minusH_uW":round(contrasts["-H"],6),
                         "signed_odd_I_odd_H_uW":round(odd_odd,6),
                         "minus_odd_I_odd_H_for_reciprocity_uW":round(-odd_odd,6),
                         "signed_odd_I_even_H_uW":round((contrasts["+H"]+contrasts["-H"])/2,6)}
    return {"predicted_peltier_uW_A":round(pred,6),"uncertainty_if_uncorrelated_uW_A":round(upred,6),
            "measured_peltier_uW_A":p,"measurement_uncertainty_uW_A":up,
            "ratio_observed_to_prediction":round(p/pred,6),
            "predicted_odd_heat_at_40mA_uW":round(pred*.040,6),"fit_value_at_40mA_uW":round(p*.040,6),
            "reciprocal_prediction_box_uW_A":[round((T-uT)*(k-uk)/(R+uR),6),round((T+uT)*(k+uk)/(R-uR),6)],
            "current_reversal_window_readings":stable,
            "zero_readout_mW":base,"thermal_effective_resistance_from_20_ohm":round(resistance,6),
            "outer_rows_mA_pred_negative_positive_even_residual_odd_mW":outer}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--extract",type=Path)
    args=parser.parse_args()
    d=load("inputs.json")
    if args.extract and extract(args.extract)!=d["figure"]:
        raise ValueError("Source extraction differs")
    r=run(d)
    if args.check:
        if r!=load("results.json"):
            raise ValueError("Results differ")
        print("3900 OK")
    else:
        print(json.dumps(r,indent=2))


if __name__=="__main__":
    main()
