"""Axial quadrupole, isotropic hyperfine, common RF field; rates in MHz/T."""
import argparse
import hashlib
import itertools
import json
import tarfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def operators(spin):
    m=np.arange(-spin,spin+1)
    ladd=np.sqrt((spin-m[:-1])*(spin+m[:-1]+1))
    plus=np.diag(ladd,-1)
    return (plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)


def spectra(data, A, B, fq):
    I=data["I"]
    gn,ge=data["gamma_n_MHz_T"],data["gamma_e_MHz_T"]
    jx,jy,jz=operators(I)
    n=len(jz)
    sx,sy,sz=(np.kron(s,np.eye(n)) for s in operators(.5))
    ix,iy,iz=(np.kron(np.eye(2),i) for i in (jx,jy,jz))
    q=-fq*(iz@iz)/2
    z=ge*sz-gn*iz
    hh=B*z+A*(sx@ix+sy@iy+sz@iz)+q
    vals,vec=np.linalg.eigh(hh)
    ids=np.argmax(abs(vec)**2,axis=1)
    assert len(set(ids))==len(vals)
    vec=vec[:,ids]
    e=vals[ids]; drive=ge*sx-gn*ix
    comm=lambda a,b:a@b-b@a
    rotation=sy+iy
    assert np.max(abs(comm(rotation,hh)-comm(rotation,q)-1j*B*drive))<1e-9
    rf=vec.conj().T@drive@vec
    ion=np.diag(-B*gn*jz-data["fQ_ion_MHz"][0]*(jz@jz)/2)
    data_rows=[]
    for j in range(n-1):
        base=abs(gn*jx[j,j+1])
        down=abs(rf[j,j+1])/base
        up=abs(rf[n+j,n+j+1])/base
        e0=e[j]-e[j+1]
        electron=e[n+j]-e[j]
        ff=e[n+j]-e[j+1]
        assert abs(ff-electron-e0)<5e-12
        data_rows.append({"lower_m":j-I, "equal_B1_down_ratio":down, "equal_B1_up_ratio":up,
                          "ion_NMR_MHz":ion[j]-ion[j+1], "electron_down_NMR_MHz":e0,
                          "electron_up_NMR_abs_MHz":abs(e[n+j]-e[n+j+1]),
                          "flipflop_minus_ESR_MHz":ff-electron})
    return data_rows


def extrema(rows,key):
    vals=[r[key] for r in rows]
    return min(vals),max(vals)


def corners(center_width):
    c,w=center_width
    return (c-w,c+w)


def calculate(d):
    obs,err=d["actual_NMR0_over_NMRplus"]
    A0=d["A_from_ESR_MHz"][0]
    A1=d["A_from_NMR_MHz"][0]
    B=d["B_T"][0]
    q=d["fQ_neutral_MHz"][0]
    results={}
    for name in ("ESR","NMR"):
        val=d[f"A_from_{name}_MHz"]
        nominal=spectra(d,val[0],B,q)
        arr=[]
        for a,b,q0 in itertools.product(corners(val),corners(d["B_T"]),corners(d["fQ_neutral_MHz"])):
            arr.extend(spectra(d,a,b,q0))
        lo,hi=extrema(arr,"equal_B1_down_ratio")
        results[name]={"seven_lines":nominal,"nominal_down_span":extrema(nominal,"equal_B1_down_ratio"),
                       "one_width_corner_down_span":[lo,hi],
                       "required_B1_0_over_plus_corner_span":[(obs-err)/hi,(obs+err)/lo],
                       "leading_order":1+val[0]/(2*d["gamma_n_MHz_T"]*B)}
    # A broad, rigorous same-field bound: axial eigenstates have a single
    # opposite-electron admixture, set by positive gap Delta and coupling v.
    amax=d["A_from_NMR_MHz"][0]+d["A_from_NMR_MHz"][1]
    bmin=min(corners(d["B_T"]))
    gn,ge=d["gamma_n_MHz_T"],d["gamma_e_MHz_T"]
    s=d["I"]
    # |m-1/2| <= I-1/2 among blocks that can mix.
    gap=(ge+gn)*bmin-(s-.5)*(amax+max(abs(x) for x in corners(d["fQ_neutral_MHz"])))
    # Both nuclear components are bounded by 1 + small mirror product.
    # |a_m| <= A L_(m-1)/(2 gap); after division by L_m,
    # upper nuclear contribution <= 1 + (A L_(m-1)/(2gap))^2.
    eta=amax*(s+.5)/(2*gap)
    results["rigorous_equal_B1_all_down_upper"] = 1+eta**2+ge*amax/(2*gn*gap)
    results["rigorous_required_B1_0_over_plus_lower"]=(obs-err)/results["rigorous_equal_B1_all_down_upper"]
    results["working_point_checks"]={
        "ESR_vs_NMR_hyperfine_MHz_difference":A1-A0,
        "dA_dV_difference_MHz_per_V":d["A_gate_MHz_per_V_NMR"][0]-d["A_gate_MHz_per_V_ESR"][0],
        "ESR_slope_times_10mV_MHz":d["A_gate_MHz_per_V_ESR"][0]*d["gate_voltage_sweep_mV_for_scale_only"]/1000,
        "leading_A_to_explain_observed_with_flat_feed_MHz":2*gn*B*(obs-1),
        "even_symmetry_centre_NMR_MHz_change":results["NMR"]["seven_lines"][3]["electron_down_NMR_MHz"]-results["ESR"]["seven_lines"][3]["electron_down_NMR_MHz"]}
    return results


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [rounded(x) for x in v]
    return float(f"{v:.9g}") if isinstance(v,(float,np.floating)) else v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--author-tar",type=Path)
    args=p.parse_args()
    data=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    if args.author_tar:
        with tarfile.open(args.author_tar) as src:
            for name,expected in data["author_tex_sha256"].items():
                assert hashlib.sha256(src.extractfile(name).read()).hexdigest()==expected
    result=rounded(calculate(data))
    path=ROOT/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("3749: OK")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
