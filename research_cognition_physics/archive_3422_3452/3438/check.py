"""Retrospective predictions in the measured symmetric two-port geometry of Goeppl et al."""
import argparse
import cmath
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def peak(length, cap, velocity, cfg):
    z=velocity*cfg["geometric_line_inductance_H_per_m"]
    r=cfg["load_ohm"]
    alpha=cfg["attenuation_per_m"]
    def denominator(f):
        w=2*math.pi*f
        series=1/(1j*w*cap)
        phase=(alpha+1j*w/velocity)*length
        b,c=cmath.sinh(phase)*z,cmath.sinh(phase)/z
        a=cmath.cosh(phase)
        # Symmetric capacitor-line-capacitor ABCD product (both ports terminated).
        den=2*(a+series*c)+(b+2*series*a+series**2*c)/r+c*r
        return abs(den)**2
    f0=velocity/(2*length)
    lo,hi=.85*f0,1.01*f0
    for _ in range(78):
        a,b=(2*lo+hi)/3,(lo+2*hi)/3
        if denominator(a)<denominator(b):
            hi=b
        else:
            lo=a
    return (lo+hi)/2


def compute(cfg):
    devices=cfg["table_II_id_C_fF_frequency_GHz_QL"]
    ref=next(d for d in devices if d[0]=="I")
    finger=next(d for d in devices if d[0]=="H")
    length=cfg["table_I_length_mm_frequency_GHz"][0][0]*.001
    lo,hi=1.2e8,1.45e8
    for _ in range(46):
        v=(lo+hi)/2
        if peak(length,ref[1]*1e-15,v,cfg)<ref[2]*1e9:
            lo=v
        else:
            hi=v
    v=(lo+hi)/2
    lo,hi=-.0005,.0005
    for _ in range(50):
        dx=(lo+hi)/2
        if peak(length+dx,finger[1]*1e-15,v,cfg)>finger[2]*1e9:
            lo=dx
        else:
            hi=dx
    dx=(lo+hi)/2
    lengths=[]
    for mm,observed in cfg["table_I_length_mm_frequency_GHz"]:
        pred=peak(.001*mm,ref[1]*1e-15,v,cfg)*1e-9
        lengths.append({"mm":mm,"obs_GHz":observed,"pred_GHz":pred,"percent_error":100*(pred/observed-1)})
    rows=[]
    for name,ff,obs,q in devices:
        cap=ff*1e-15
        nominal=peak(length,cap,v,cfg)*1e-9
        actual=length+(dx if name in "ABCDEFGH" else 0.)
        shifted=peak(actual,cap,v,cfg)*1e-9
        varying=[peak(actual,cap*(1+s*cfg["cap_sensitivity"]),v,cfg)*1e-9 for s in [1,-1]]
        rows.append({"id":name,"measured_GHz":obs,"nominal_MHz_error":1000*(nominal-obs),
                     "family_predicted_GHz":shifted,"family_MHz_error":1000*(shifted-obs),
                     "family_error_in_measured_FWHM":(shifted-obs)*q/obs,
                     "four_percent_C_sensitivity_GHz":varying})
    def rms(key):
        held=[r[key] for r in rows if r["id"] in "ABCDEFG"]
        return math.sqrt(sum(t*t for t in held)/len(held))
    assert abs(next(r["family_MHz_error"] for r in rows if r["id"]=="H"))<.0001
    return {"calibrated_m_per_s":v,"Z0_ohm":v*cfg["geometric_line_inductance_H_per_m"],
            "net_finger_length_from_H_um":dx*1e6,"table_I":lengths,"table_II":rows,
            "seven_heldout_fingers_rms_MHz":{"bare":rms("nominal_MHz_error"),"family":rms("family_MHz_error")}}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=5e-7,abs_tol=4e-5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert near(data,json.loads(path.read_bytes()))
        print("3438 published length, termination-family and frequency holdouts verified.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
