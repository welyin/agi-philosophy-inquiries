"""Cross-field predictions from independent Ramsey runs and the same period's flux monitors."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent


def source_rows(path,cfg):
    import pdfplumber
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["source_sha256"]
    with pdfplumber.open(path) as pdf:
        pages=[pdf.pages[i].extract_text() for i in (228,229,230)]
    frequencies={}
    for line in pages[2].splitlines():
        a=line.split()
        if len(a)>=8 and a[0].startswith("5.") and "(" in a[7]:
            frequencies[a[0]]=float(a[6])
    out={}
    for text,is_drive in [(pages[0],False),(pages[1],True)]:
        for line in text.splitlines():
            a=line.split()
            if len(a)!=10 or not a[0].startswith("5.") or a[-1] not in ("7-RamsEy-1000V","9-RamsEy-1750V"):
                continue
            voltage=a[-1].split("-")[-1]
            key=voltage+("_drive" if is_drive else "_reference")
            out.setdefault(key,[]).append([a[0],frequencies[a[0]] if is_drive else None,
                                         float(a[3]),int(a[4]),int(a[5]),float(a[6]),int(a[7]),int(a[8])])
    assert {k:len(v) for k,v in out.items()}=={
        "1000V_reference":2,"1750V_reference":1,"1000V_drive":9,"1750V_drive":5}
    return out


def measurement(rows):
    # Pool exposures, subtract each run's own scaled shutter-background counts.
    d=m=var_d=var_m=0.
    for rid,f,t,nd,nm,tb,bd,bm in rows:
        var_d+=nd+bd*(t/tb)**2
        var_m+=nm+bm*(t/tb)**2
        d+=nd-bd*t/tb
        m+=nm-bm*t/tb
    assert min(d,m)>0
    return d/m, var_d/d**2 + var_m/m**2


def run(c):
    g0,gl,gh=c["fit_g_m_s2"]
    sg0,sgl,sgh=c["sigma_g_m_s2"]
    v0,vl,vh=c["voltage_V"]
    lever=(vh-v0)/(vl-v0)
    pred=g0+lever*(gl-g0)
    err=math.sqrt(((1-lever)*sg0)**2+(lever*sgl)**2+sgh**2)
    signal_hz=lambda g:c["nu24_zero_Hz"]*(g/g0)**(2/3)
    per_e=c["e_C"]*c["field_MV_m"][1]*1e6/c["mass_kg"]
    q_difference=(gl-g0)/per_e
    q_width=math.hypot(sg0,sgl)/per_e
    # Beam-line transmission, independent of converting the line position into gravity.
    scans=c["rates"]
    groups={}
    for voltage in ("1000V","1750V"):
        data={}
        for row in scans[voltage+"_drive"]:
            key=min((385.614,388.614,392.614,396.614,399.614),key=lambda x:abs(x-row[1]))
            assert abs(key-row[1])<.012
            data.setdefault(key,[]).append(row)
        scale, ref_relvar=measurement(scans[voltage+"_reference"])
        groups[voltage]={}
        for freq,rows in data.items():
            ratio,relvar=measurement(rows)
            transmission=ratio/scale
            groups[voltage][freq]=(transmission,transmission*math.sqrt(relvar+ref_relvar))
    comparison=[]
    assert groups["1000V"].keys()==groups["1750V"].keys()
    for f in sorted(groups["1000V"]):
        (lo,slo),(hi,shi)=[groups[k][f] for k in ("1000V","1750V")]
        comparison.append({"matched_frequency_Hz":f,"low_transmission":lo,
                           "high_transmission":hi,"low_minus_high":lo-hi,
                           "conditional_counting_width_of_difference":math.hypot(slo,shi)})
    even_pred=g0+(gl-g0)*(vh**2-v0**2)/(vl**2-v0**2)
    return {"same_field_sign_holdout":{"field_lever":lever,"g_pred":pred,"g_read":gh,
              "residual_pred_minus_read":pred-gh,"conditional_combined_width":err,
              "zero_charge_prediction":g0,"even_field_prediction":even_pred,
              "separation_odd_even":abs(pred-even_pred),"nu_pred_Hz":signal_hz(pred),
              "nu_from_high_fit_Hz":signal_hz(gh),
              "low_field_inferred_q_over_e_approx":q_difference,
              "low_field_conditional_width_q_over_e":q_width,
              "max_width_without_g_covariances":abs(1-lever)*sg0+lever*sgl+sgh},
            "same_species_rate_holdouts":comparison,
            "rms_transmission_difference":math.sqrt(statistics.mean(v["low_minus_high"]**2 for v in comparison)),
            "max_transmission_difference":max(abs(v["low_minus_high"]) for v in comparison),
            "reference_net_detector_per_million_monitor":{s:1e6*measurement(scans[s+"_reference"])[0]
                    for s in ("1000V","1750V")}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):compare(u,v)
    elif isinstance(a,float):
        assert math.isclose(a,b,abs_tol=1e-26,rel_tol=1e-10),(a,b)
    else:assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source:
        assert source_rows(args.source,cfg)==cfg["rates"]
    result=run(cfg)
    output=HERE/"results.json"
    if args.check:
        compare(result,json.loads(output.read_text(encoding="utf8")))
        print("3881: charge-sensitive neutron gravitational levels and five independent high-field count groups checked")
    else:
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
