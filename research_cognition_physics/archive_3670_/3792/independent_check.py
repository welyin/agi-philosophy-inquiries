"""Replay a cross-field holdout on the measured one-tone parallel-field current table."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent

def read(p):
    return json.loads((HERE/p).read_text(encoding="utf8"))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,out):
    (HERE/p).write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

def extract(cfg,source):
    data=source/cfg["source"]
    readme=source/cfg["readme"]
    assert digest(data)==cfg["source_sha256"] and digest(readme)==cfg["readme_sha256"]
    assert "Fig. 3A - I1_3839.dat" in readme.read_text()
    lines=data.read_text().splitlines()
    frequency=np.array(lines[2].split(),float)
    a=np.array([l.split() for l in lines[3:]],float)
    field=a[:,0]
    spectra=1e12*a[:,1:]
    assert np.allclose(field,np.arange(0,201,5)) and np.allclose(frequency,np.arange(262.50,261.49,-.01))
    centers=cfg["training_MHz"]+cfg["holdout_MHz"]
    spectra_by_f={}
    for center in centers:
        indices=np.flatnonzero(abs(frequency-center)<.02001)
        assert len(indices)==5
        spectra_by_f[str(center)]={str(frequency[i]):np.round(spectra[:,i],7).tolist() for i in indices}
    return {"field_mT":field.tolist(),"frequency_windows_current_pA":spectra_by_f}

def contrast(f,current,order):
    if order==1:
        def average(a,b):
            return current[(a<=f)&(f<=b)].mean()
        return [average(20,35)-average(45,60),average(70,85)-average(95,110)]
    at=lambda v:current[f==v][0]
    return [at(20)-2*at(40)+at(60),at(70)-2*at(90)+at(110)]

def resolved(f,v,heights,sep):
    smooth=np.convolve(v,[.25,.50,.25],"same")
    ids=[i for i in range(1,len(f)-1) if 20<=f[i]<=115 and smooth[i]<smooth[i-1] and smooth[i]<=smooth[i+1]]
    pairs={}
    for h in heights:
        found=[]
        for a,b in zip(ids,ids[1:]):
            saddle=max(smooth[a:b+1])-max(smooth[a],smooth[b])
            if f[b]-f[a]>=sep and saddle>=h:
                found.append([float(f[a]),float(f[b]),float(saddle)])
        pairs[str(h)]=found
    mask=np.flatnonzero((f>=20)&(f<=115))
    bottom=mask[np.argmin(smooth[mask])]
    # A uniform per-pixel current error epsilon remains <=epsilon after unit-weight smoothing.
    # Thus any admissible minimum lies within 2 epsilon of the observed minimum.
    bands={}
    for epsilon in (.15,.3,.5):
        options=mask[smooth[mask]-smooth[bottom]<=2*epsilon+1e-12]
        bands[str(epsilon)]=[float(f[options[0]]),float(f[options[-1]])]
    return {"broad_minimum_mT":float(f[bottom]),"two_resolved":pairs,"minimum_bounds_by_pixel_error_pA":bands}

def calc(cfg,samples):
    field=np.array(samples["field_mT"])
    groups=cfg["training_MHz"]+cfg["holdout_MHz"]
    out={}
    for hw in (cfg["primary_group_halfwidth_MHz"],cfg["sensitivity_group_halfwidth_MHz"]):
        local=[]
        for center in groups:
            row=samples["frequency_windows_current_pA"][str(center)]
            current=np.array([v for f,v in row.items() if abs(float(f)-center)<=hw+.000001])
            assert len(current) in (3,5)
            spec=current.mean(axis=0)
            det=resolved(field,spec,cfg["saddle_height_pA"],cfg["minimum_separation_mT"])
            det["expected_rest_fields_mT"]=[center/(g*cfg["mu_B_over_h_MHz_per_mT"]) for g in cfg["g_parallel"]]
            det["expected_rest_intervals_mT"]=[[center/((g+err)*cfg["mu_B_over_h_MHz_per_mT"]),center/((g-err)*cfg["mu_B_over_h_MHz_per_mT"])] for g,err in zip(cfg["g_parallel"],cfg["g_uncertainty"])]
            local.append((center,current,det))
        band={}
        for order in (1,2):
            train=cfg["training_MHz"]
            xx,yy=[],[]
            ext=[]
            for center,current,_ in local:
                v=np.array([contrast(field,c,order) for c in current])
                x,y=v.mean(axis=0)
                xx.append(x);yy.append(y)
                ext.append({"within_window_ranges_pA":np.ptp(v,axis=0).tolist(),"x":x,"y":y})
            xx,yy=np.array(xx),np.array(yy)
            n=len(train)
            design=np.column_stack([np.ones(n),xx[:n]])
            coef=np.linalg.lstsq(design,yy[:n],rcond=None)[0]
            pred=coef[0]+coef[1]*xx
            residual=yy-pred
            for i,p in enumerate(ext):
                p.update({"MHz":groups[i],"pred_y":pred[i],"observed_minus_predicted_pA":residual[i],
                          "x_outside_training_range":bool(xx[i]<min(xx[:n]) or xx[i]>max(xx[:n]))})
            rmse=lambda d:float(np.sqrt(np.mean(d**2)))
            band[str(order)]={"intercept":coef[0],"slope":coef[1],"training_rmse_pA":rmse(residual[:n]),
                              "holdout_rmse_pA":rmse(residual[n:]),"constant_holdout_rmse_pA":rmse(yy[n:]-yy[:n].mean()),
                              "fixed_calibration_halfwidth_per_current_to_cover_all_pA":max(abs(residual[n:]))/((2 if order==1 else 4)*(1+abs(coef[1]))),
                              "calibration_then_holdout":ext}
        band["peaks"]={str(center):det for center,_,det in local}
        out[str(hw)]=band
    return out

def similar(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(similar(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(similar(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-dir",type=Path)
    args=ap.parse_args()
    cfg=read("independent_inputs.json")
    if args.source_dir:
        features=extract(cfg,args.source_dir)
        if args.check:
            assert features==read("independent_windows.json")
        else:
            write("independent_windows.json",features)
    else:
        features=read("independent_windows.json")
    out=calc(cfg,features)
    if args.check:
        assert similar(out,read("independent_results.json"))
        print("3792 Fig 3A measured single-tone table, two field contrasts and frequency holdouts reproduced")
    else:
        write("independent_results.json",out)
