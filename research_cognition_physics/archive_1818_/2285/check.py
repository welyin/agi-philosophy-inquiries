"""Reproduce the two charge readouts from the authors' released numerical tables."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def fit_charge(rows, cut, direction, constants, partition=1.0):
    """Least-squares finite-temperature DC excess noise, with measured zero reference."""
    e = constants["e_C"]
    thermal_uV = 2e6 * constants["k_B_J_K"] * constants["T_off_K"] / e
    selected = [(abs(v), s * 1e30, abs(i)) for v, s, i in rows
                if abs(v) >= cut and (direction == 0 or v * direction > 0)]
    def errors(charge):
        return [s - 2 * e * current * 1e21 * partition
                * (charge / math.tanh(charge * voltage / thermal_uV) - thermal_uV / voltage)
                for voltage, s, current in selected]
    # In these windows the coth correction is tiny. Solve the full noise law anyway.
    lo, hi = 0.01, 1.2
    for _ in range(80):
        x, y = (2*lo+hi)/3, (lo+2*hi)/3
        if sum(r*r for r in errors(x)) <= sum(r*r for r in errors(y)):
            hi = y
        else:
            lo = x
    value = (lo+hi)/2
    residual = errors(value)
    return {"n": len(selected), "q_over_e": value,
            "rms_noise_1e_minus30": math.sqrt(sum(r*r for r in residual)/len(residual))}


def calculate(cfg):
    const = cfg["physical"]
    tab = {k: v["rows"] for k, v in cfg["tables"].items()}
    e, h = const["e_C"], const["h_J_s"]
    # Current in nA, S in A²/Hz, voltage in microvolts.
    a = []
    for (v,s), (vi,i) in zip(tab["Fig2B"], tab["FigS3"], strict=True):
        if abs(v) < .01 and abs(vi) < .01:
            continue
        assert abs(v-vi) < .01
        a.append((v, s * 1e-30, i))
    b = [(v,s,i) for v,s,i in tab["FigS2-a-b"] if i is not None]
    # 17 GHz inner-edge control has no released paired current curve. Use its own R.
    b17 = [(v,s, const["r_B17"] * e**2/(15*h) * v * 1e3) for v,s in tab["Fig3-B"]]
    a_linear = [(v,s * 1e-30,const["r_A"] * e**2/(3*h) * v * 1e3)
                for v,s in tab["Fig2B"]]
    scans = {}
    groups = (("A",a,1.0),("B10",b,1.0),("B17",b17,1-const["r_B17"]),
              ("A_linear_control",a_linear,1-const["r_A"]))
    for name, rows, partition in groups:
        windows = {str(cut): {label: fit_charge(rows,cut,sgn,const,partition)
                              for label,sgn in (("both",0),("minus",-1),("plus",1))}
                   for cut in cfg["protocol"]["fit_voltage_cuts_uV"]}
        scans[name] = windows
    primary = str(cfg["protocol"]["primary_cut_uV"])
    predicted = []
    for denom, key in ((3,"Fig2-D"),(5,"Fig3-D")):
        for f, fj, width in tab[key]:
            if fj is None:
                continue
            name = "A" if denom == 3 else "B"+str(int(f))
            dc = scans[name][primary]["both"]["q_over_e"]
            scale = 1e15*h/e
            observed = scale * denom * fj
            error = scale * denom * width
            point = scale*f/dc
            predicted.append({"channel":name,"drive_GHz":f,"dc_q_over_e":dc,
                              "onset_pred_uV":point,"onset_RFfit_uV":observed,
                              "RFfit_SEM_uV":error,"pred_minus_fit_uV":point-observed,
                              "within_reported_RF_width":abs(point-observed)<=error,
                              "RF_only_q_over_e":f/(denom*fj)})
    same_frequency = []
    for f in (10,17):
        first,second=[row for row in predicted if row["drive_GHz"]==f]
        ratio = lambda row: row["onset_RFfit_uV"]
        a0,b0 = ratio(first),ratio(second)
        da,db = first["RFfit_SEM_uV"],second["RFfit_SEM_uV"]
        same_frequency.append({"f_GHz":f,"measured_ratio_B_to_A":b0/a0,
                               "one_width_rectangle":[(b0-db)/(a0+da),(b0+db)/(a0-da)],
                               "predicted_ratio_with_DC_only":first["dc_q_over_e"]/second["dc_q_over_e"]})
    frequency_transfer = []
    for row in predicted:
        if row["drive_GHz"] == 10:
            continue
        low = next(r for r in predicted if r["drive_GHz"] == 10
                   and r["channel"][0] == row["channel"][0])
        factor = row["drive_GHz"]/10
        pred = low["onset_RFfit_uV"]*factor
        radius = low["RFfit_SEM_uV"]*factor + row["RFfit_SEM_uV"]
        frequency_transfer.append({"channel":row["channel"],"drive_GHz":row["drive_GHz"],
                                   "from_10GHz_uV":pred,"pred_minus_fit_uV":pred-row["onset_RFfit_uV"],
                                   "one_width_rectangle_halfwidth_uV":radius,
                                   "intervals_overlap":abs(pred-row["onset_RFfit_uV"])<=radius})
    bounds = {str(n): [4**(-n)*(1-1/(16*(n+1)))**2,
                       4**(-n)/(1-1/(4*(n+1)))**2] for n in (1,3,5)}
    assert bounds["1"][0]>bounds["3"][1]>bounds["5"][1]
    return {"round":2285,"dc_fits":scans,"rf_voltage_holdouts":predicted,
            "two_gate_voltage_ratios":same_frequency,"transfer_from_10GHz":frequency_transfer,
            "weak_drive_half_amplitude_bounds":bounds}


def rounded(item):
    if isinstance(item,dict):
        return {key:rounded(value) for key,value in item.items()}
    if isinstance(item,list):
        return [rounded(value) for value in item]
    if isinstance(item,float):
        return round(item,8)
    return item


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--archive",type=Path,help="optional original Zenodo DataFile.zip")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.archive:
        assert hashlib.sha256(args.archive.read_bytes()).hexdigest()==cfg["archive_sha256"]
        with ZipFile(args.archive) as archive:
            for table in cfg["tables"].values():
                assert hashlib.sha256(archive.read(table["member"])).hexdigest()==table["sha256"]
    out=json.dumps(rounded(calculate(cfg)),ensure_ascii=False,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if out!=path.read_text(encoding="utf-8"):
            raise SystemExit("results differ")
    else:
        path.write_text(out,encoding="utf-8")
    print("2285",hashlib.sha256(out.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()

