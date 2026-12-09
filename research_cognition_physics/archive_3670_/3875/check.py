"""Virgo quantum readout: two frequency bands, a force-noise crossing and a mixed probe."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent

def extract_rows(source):
    import hashlib
    import pdfplumber
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "f61bc864006dc9086c5242e5062045d98892ac38fd426ffaedb005e6ddba36d4"
    colors = {(0.41176,0.74118,0.27059),(0.96471,0.92157,0.07451)}
    with pdfplumber.open(source) as pdf:
        page = pdf.pages[7]
        box, = [r for r in page.rects if r["width"]>210 and r["height"]>130]
        xmin,xmax,top,bottom = (box[k] for k in ("x0","x1","top","bottom"))
        norms = lambda o: o["stroking_color"] in colors
        circles = [o for o in page.curves if norms(o) and abs(o["width"]-1.9)<0.03 and abs(o["height"]-1.9)<0.03]
        rows=[]
        for o in sorted(circles,key=lambda o:o["x0"]):
            px=(o["x0"]+o["x1"])/2
            py=(o["top"]+o["bottom"])/2
            lines=[q for q in page.lines if norms(q)]
            vertical=[q for q in lines if abs(q["x0"]-px)<0.01 and q["height"]>3 and q["width"]<0.001]
            caps=[q for q in lines if abs((q["top"]+q["bottom"])/2-py)<0.01 and abs(q["height"]-1.897)<0.02 and q["width"]<0.001 and abs(q["x0"]-px)<0.3]
            assert len(vertical)==2 and len({round(q["x0"],3) for q in caps})==2
            rows.append([round(v,4) for v in (4+12*(px-xmin)/(xmax-xmin),
                4+12*(bottom-py)/(bottom-top),6*(max(q["x0"] for q in caps)-min(q["x0"] for q in caps))/(xmax-xmin),
                6*(max(q["bottom"] for q in vertical)-min(q["top"] for q in vertical))/(bottom-top))])
        assert len(rows)==6
        return rows

def crossing(cfg, finesse, power, gain):
    # Positive root of y(1+y/fp**2)=a, with y=f**2.
    c=cfg["c_m_per_s"]
    fp=c/(4*finesse*cfg["arm_length_m"])
    a=(4*finesse)**2*power*gain/(math.pi**3*cfg["mass_kg"]*cfg["wavelength_m"]*c)
    value=math.sqrt(2*a/(1+math.sqrt(1+4*a/fp**2)))
    assert math.isclose(value**2*(1+(value/fp)**2),a,rel_tol=1e-13)
    return value,fp,a

def calculate(cfg):
    rows=cfg["figure4"]
    res=[y-x for x,y,_,_ in rows]
    widths=[sx+sy for _,_,sx,sy in rows]
    # The offset intervals intersect precisely when every pair intersects (1 dimension).
    k,i,j=max(((abs(res[i]-res[j])/(widths[i]+widths[j]),i,j)
              for i in range(len(rows)) for j in range(i)))
    offset_min=max(r-k*w for r,w in zip(res,widths))
    offset_max=min(r+k*w for r,w in zip(res,widths))
    assert abs(offset_max-offset_min)<1e-12
    assert abs(offset_min)<=cfg["published_data"]["model_allowance_dB"]
    physical=cfg["physical_scales"]
    scales=[physical[key] for key in ("finesse","input_power_W","power_gain")]
    f,fp,a=crossing(physical,*(p[0] for p in scales))
    corners=[crossing(physical,*(p[0]+s*p[1] for p,s in zip(scales,signs)))[0]
             for signs in itertools.product((-1,1),repeat=3)]
    ftest=cfg["illustrative"]["probe_frequencies_Hz"]
    # RPN/shot; valid for the loss-independent difference of swapped squeezing axes.
    powers={str(t):(a/(t*t*(1+(t/fp)**2)))**2 for t in ftest}
    x=cfg["illustrative"]["squeeze_x"]
    r=math.log((1+x)/(1-x))
    occ=math.sinh(r)**2
    lam=cfg["illustrative"]["mixed_gain_abs"]
    incl=[eta for eta in [1,physical["injection_efficiency"][0]]]
    populated=[1-1/math.sqrt(1+eta*(2-eta)*occ) for eta in incl]
    assert math.isclose(populated[0],2*x*x/(1+x*x))
    return {"cross_band_y_minus_x_dB":res,"rms_dB":math.sqrt(sum(z*z for z in res)/len(res)),
        "extreme_pair_1_based":[j+1,i+1],"pair_high_difference_dB":rows[i][0]-rows[j][0],
        "pair_low_difference_dB":rows[i][1]-rows[j][1],
        "shared_offset_minimax_width_multiplier":k,"common_offset_at_first_contact_dB":offset_min,
        "min_lower_minus_max_permitted_upper_at_one_width_dB":max(r-w for r,w in zip(res,widths))-min(r+w for r,w in zip(res,widths)),
        "cavity_pole_Hz":fp,"swapped_spectra_equality_Hz":f,"input_scale_corner_range_Hz":[min(corners),max(corners)],
        "bare_RPN_to_SN_power_ratio":powers,"squeezed_mean_photons_one_mode":occ,
        "nonvacuum_probability_pure_and_after_loss":populated,"joint_kick_gain_spread_pure_and_after_loss":[2*lam*q for q in populated]}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-pdf",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_pdf:
        assert extract_rows(args.source_pdf)==cfg["figure4"]
    output=calculate(cfg)
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf8"))==output
        print("3875 verified: six paired readings, joint offset, spectral crossing and mixed force")
    else:
        with dest.open("x",encoding="utf8") as stream:
            stream.write(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
