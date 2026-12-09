"""Recompute scattering calibration and the held-out red/blue carrier thermometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def verify_pdf(path,d):
    import pdfplumber
    assert hashlib.sha256(path.read_bytes()).hexdigest()==d["source"]["sha256"]
    with pdfplumber.open(path) as pdf:
        p=pdf.pages[5]
        for name,rgb in d["colours"].items():
            rows=sorted([[round(line["x0"],5),round(line["top"],5),round(line["bottom"],5)]
                         for line in p.lines if line["stroking_color"]==tuple(rgb)
                         and line["width"]<.01 and 78<line["x0"]<286 and line["top"]<250
                         and abs(line["x0"]-187.57)>.03])
            assert rows==d["record"][name]
            fills={"near":(0.50196,0.50196,0.50196),"red":(0.94902,0.,0.047059),
                   "blue":(0.2549,0.41177,0.88235)}
            centres=[((q["x0"]+q["x1"])/2,(q["top"]+q["bottom"])/2)
                     for q in p.curves if q["non_stroking_color"]==fills[name]
                     and 4.1<q["width"]<4.3 and 4.1<q["height"]<4.3]
            for x,top,bottom in rows:
                assert any(abs(a-x)<0.005 and abs(b-(top+bottom)/2)<0.005 for a,b in centres)


def decode(d):
    a=d["axis"]
    sx=12000/(a["X12000_pt"]-a["X0_pt"])
    sy=60/(a["Y0_pt"]-a["Y60_pt"])
    out={}
    for key,rows in d["record"].items():
        x,y1,y2=np.array(rows).T
        N=(x-a["X0_pt"])*sx
        assert abs(N[0])<0.1 and np.all(np.diff(N)>0)
        N[0]=0
        out[key]=(N,(a["Y0_pt"]-(y1+y2)/2)*sy,(y2-y1)*sy/2)
    return out


def summarize(d):
    records=decode(d)
    p=d["physics"]
    h=p["h_Js"]; hb=h/(2*np.pi)
    m=p["mass_u"]*p["u_kg"]
    k=2*np.pi/p["wavelength_m"]
    g=2*np.pi*p["gamma_over_2pi_Hz"]
    B=2*np.pi*p["Zeeman_over_2pi_Hz"]
    fx=p["absorption_projection_squared"]
    fs=p["emission_projection_squared"]
    hf=h*p["radial_Hz"]
    recoil_J=(fx+fs)*(hb*k)**2/(2*m)
    r_phys=recoil_J/hf

    def optical(detuning,s):
        det=2*np.pi*1e6*detuning
        sp=(s*g/B)**2/216+(8/3)*(B/g)**2
        den=(1+sp)*g**2+4*det**2
        rate=g**3*s/(18*den)
        beta=8*det*hb*fx*k*k/(m*den)
        return rate,beta

    def driver(beta,N):
        x=np.asarray(beta)*N
        # Analytic zero-detuning limit of expm1(x)/x.
        return N*np.divide(np.expm1(x),x,out=np.ones_like(x,dtype=float),where=x!=0)

    s=p["saturation"]
    dn=p["detuning_MHz"]["near"]
    _,bn=optical(dn,s)
    N,y,err=records["near"]
    short=(N>0)&(N<=1500)
    dy=y[short]-y[0]*np.exp(bn*N[short])
    cov=np.diag(err[short]**2)+err[0]**2*np.outer(np.exp(bn*N[short]),np.exp(bn*N[short]))
    G=driver(bn,N[short])
    cinvG=np.linalg.solve(cov,G)
    r_fit=(cinvG@dy)/(G@cinvG)
    r_width=1/np.sqrt(G@cinvG)
    baseline_cov_r=-(cinvG@np.exp(bn*N[short]))/(G@cinvG)*err[0]**2
    out={}
    for name in ["red","near","blue"]:
        N,y,err=records[name]
        j=int(np.argmin(abs(N-d["heldout_target_scatterings"])))
        dm=p["detuning_MHz"][name]
        rate,beta=optical(dm,s)
        A=np.exp(beta*N[j])
        G=driver(beta,N[j])
        empirical=A*y[0]+r_fit*G
        pure=A*y[0]+r_phys*G
        # Sensitivity at fixed originally labelled expected count and at fixed
        # duration. The latter recomputes the expected count using a rate ratio.
        grid=np.linspace(dm-p["detuning_band_MHz"],dm+p["detuning_band_MHz"],4001)
        gr,gb=optical(grid,s)
        fixed_counts=np.exp(gb*N[j])*y[0]+r_phys*driver(gb,N[j])
        corrected_N=N[j]*gr/rate
        fixed_time=np.exp(gb*corrected_N)*y[0]+r_phys*driver(gb,corrected_N)
        cross=2*A*G*baseline_cov_r if name=="near" else 0.
        width=np.sqrt(err[j]**2+(A*err[0])**2+(G*r_width)**2+cross)
        out[name]={"points":len(N),"N_fig3":N[j],"n_measured":y[j],"n_width":err[j],
                   "n_baseline":y[0],"beta_per_scattering":beta,
                   "independent_optical_n_prediction":pure,"one_rate_calibrated_n_prediction":empirical,
                   "read_minus_calibrated":y[j]-empirical,"conditional_difference_width":width,
                   "optical_pred_sampled_detuning_band_fixed_plotted_N":[min(fixed_counts),max(fixed_counts)],
                   "optical_pred_sampled_detuning_band_fixed_duration":[min(fixed_time),max(fixed_time)],
                   "last_plotted_N":N[-1],
                   "last_time_ms_implied_by_caption_rate":N[-1]/(2*np.pi*p["reported_long_rate_MHz_over_2pi"][name]*1e6)*1e3}
    b,r=out["blue"],out["red"]
    excess=b["n_measured"]-r["n_measured"]
    sigma=np.hypot(b["n_width"],r["n_width"])
    assert b["N_fig3"]-r["N_fig3"]<12 and 43<excess<44
    assert 9<r["independent_optical_n_prediction"]<11 and 70<b["independent_optical_n_prediction"]<82
    return {"parameters":{"quantum_J":hf,"effective_recoil_J":recoil_J,
                          "theoretical_quanta_per_scattered_photon":r_phys,
                          "low_near_calibration_N":records["near"][0][short].tolist(),
                          "calibrated_quanta_per_scattered_photon":r_fit,"conditional_width":r_width},
            "heldout_and_near_reference":out,
            "blue_minus_red":{"plotted_N_mismatch":b["N_fig3"]-r["N_fig3"],
                             "quanta":excess,"conditional_width_quanta":sigma,
                             "energy_J":excess*hf,"conditional_width_J":sigma*hf},
            "curve_reconstruction":"Figure 3 energy data only use coloured vertical bars; model lines excluded."}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--verify-pdf",type=Path)
    args=p.parse_args()
    inputs=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.verify_pdf:
        verify_pdf(args.verify_pdf,inputs)
    result=rounded(summarize(inputs))
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3886 OK",result["blue_minus_red"]["quanta"],result["parameters"]["calibrated_quanta_per_scattered_photon"])
