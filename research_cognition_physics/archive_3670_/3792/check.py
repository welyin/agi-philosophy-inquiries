"""Independent currents at eight fixed detunings. Optional replay of author matrices."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def write(name, data):
    (HERE/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

def extract(path,cfg,side=None,grid=None):
    lines=path.read_text().splitlines()
    power=np.fromstring(lines[2],sep=" ")
    table=np.loadtxt(lines[3:])
    if side:
        # Same calibrated absolute field, opposite physical field.
        table=table[side*table[:,0]>=0].copy()
        table[:,0]*=side
    table=table[np.argsort(table[:,0])]
    field=table[:,0]; current=table[:,1:]
    if side:
        use=np.isclose(power,np.round(power))
        power=power[use]; current=current[:,use]
        if grid=="coarse":
            newfield=np.linspace(0,150,91)
            current=np.stack([np.interp(newfield,field,col) for col in current.T],axis=1)
            field=newfield
    step=float(np.median(np.diff(field)))
    assert np.max(abs(np.diff(field)-step))<1e-4 and np.all(np.diff(power)==1)
    smooth=(current[:-2]+2*current[1:-1]+current[2:])/4
    slopes=np.gradient(smooth,axis=0)
    field=field[1:-1]
    bounds=cfg["raw_power_interval"]; lag=cfg["power_separation"]
    pairs=[k for k,p in enumerate(power) if bounds[0]<=p<=bounds[1]-lag]
    raw={}
    m=cfg["maximum_field_shift_steps"]
    for adjustment in [-1,0,1]:
        lo,hi=cfg["aligned_field_mT"]
        indices=np.where((field>=lo+adjustment*step-1e-4)&(field<=hi-adjustment*step+1e-4))[0]
        rows=[]
        for k in pairs:
            first=slopes[indices,k].copy()
            first-=first.mean()
            scores=[]
            for off in range(-m,m+1):
                second=slopes[indices+off,k+lag].copy()
                second-=second.mean()
                scores.append(np.dot(first,second)/(np.linalg.norm(first)*np.linalg.norm(second)))
            j=int(np.argmax(scores))
            peak=j-m
            if 0<j<2*m:
                left,center,right=scores[j-1:j+2]
                peak+=0.5*(left-right)/(left-2*center+right)
            rows.append([int(power[k]),round(float(peak*step),8),round(float(scores[j]),8),bool(0<j<2*m)])
        raw[str(adjustment)]=rows
    return {"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"field_step_mT":round(step,8),
            "table_shape":[len(field)+2,len(power)],"pairs_by_window":raw}

def summarize(pack,cfg):
    output={}
    for panel,scan in pack.items():
        if panel=="mirror": continue
        windows={}
        for key,rows in scan["pairs_by_window"].items():
            good=[r for r in rows if r[2]>=cfg["minimum_pair_correlation"] and r[3]]
            sparse=[r for r in good if (r[0]-cfg["raw_power_interval"][0])%(cfg["power_separation"]+1)==0]
            def quartiles(data):
                return list(map(float,np.percentile([r[1] for r in data],[25,50,75]))) if data else None
            windows[key]={"accepted":len(good),"total":len(rows),"quartiles_mT":quartiles(good),
                "nonoverlap":len(sparse),"nonoverlap_quartiles_mT":quartiles(sparse)}
        medians=[windows[k][f][1] for k in windows for f in ("quartiles_mT","nonoverlap_quartiles_mT")
                 if windows[k][f] is not None]
        threshold=cfg["minimum_absolute_signal_steps"]*scan["field_step_mT"]
        supported=all(s["accepted"]>=s["total"]/2 and s["nonoverlap"]>=2 for s in windows.values())
        sign=0
        if supported and min(medians)>threshold:sign=1
        if supported and max(medians)<-threshold:sign=-1
        output[panel]={"window_tests":windows,"robust_direction":sign,"median_window_and_disjoint_range": [min(medians),max(medians)] if medians else None}
    f=cfg["frequency_MHz"]; c=cfg["bohr_magneton_over_h_MHz_per_mT"]
    bounds=[[f/(c*(g+dg)),f/(c*g),f/(c*(g-dg))] for g,dg in cfg["axial_g"]]
    return {"field_from_axial_g_mT":bounds,"panels":output,"mirror_power_holdout":mirror_summary(pack["mirror"])}

def mirror_extract(path):
    lines=path.read_text().splitlines()
    power=np.fromstring(lines[2],sep=" "); rows=np.loadtxt(lines[3:])
    rows=rows[np.argsort(rows[:,0])]; axis=rows[:,0]; hist=rows[:,1:]*1e12
    keep=np.where((axis>=35)&(axis<=115))[0]
    paired=np.argmin(abs(axis[:,None]+axis[keep]),axis=0)
    assert np.max(abs(axis[paired]+axis[keep]))<1e-4
    x,y=hist[keep].copy(),hist[paired].copy()
    baseline=(power>=-50)&(power<=-45)
    for a in (x,y):a-=a[:,baseline].mean(axis=1,keepdims=True)
    measures={}
    for name,subset in {"all":np.arange(len(keep)),"even":np.arange(0,len(keep),2),
               "odd":np.arange(1,len(keep),2),"low_half":np.arange(len(keep)//2),
               "high_half":np.arange(len(keep)//2,len(keep))}.items():
        xp,yp=x[subset].copy(),y[subset].copy()
        xp-=xp.mean(axis=0);yp-=yp.mean(axis=0)
        measures[name]={}
        for stage,(l,r) in {"train":(-40,-25),"test":(-20,0)}.items():
            used=(power>=l)&(power<=r)
            a,b=xp[:,used].ravel(),yp[:,used].ravel()
            measures[name][stage]=[len(a),float(a@a),float(a@b),float(b@b)]
    return measures

def mirror_summary(data):
    out={}
    for name,t in data.items():
        _,xx,xy,yy=t["train"]; gain=xy/xx
        n,x2,c,y2=t["test"]
        sse=y2-2*gain*c+gain**2*x2
        # Even with arbitrary post-hoc gain, each centered readout's RMS perturbation
        # must reach this value before exact proportionality becomes possible.
        floors=[]
        for sign in [-1,1]:
            z=float(np.clip((x2+sign*c)/(x2+y2+2*sign*c),0,1))
            floors.append(math.sqrt(max(0,(z*z*y2+(1-z)**2*x2-2*sign*z*(1-z)*c)/n)))
        out[name]={"train_gain":gain,"test_points":n,"observed_rms_pA":math.sqrt(y2/n),
            "fixed_gain_one_error_rms_pA":math.sqrt((y2-2*c+x2)/n),
            "train_gain_error_rms_pA":math.sqrt(sse/n),"test_sse_reduction_fraction":1-sse/y2,
            "test_correlation":c/math.sqrt(x2*y2),"two_readout_error_floor_pA":min(floors)}
    return out

def equivalent(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-9)
    return a==b

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--source-dir",type=Path)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--freeze",action="store_true")
    args=cli.parse_args(); cfg=read("inputs.json")
    if args.source_dir:
        manifest=(args.source_dir/cfg["source_manifest_file"]).read_text()
        for k,file in cfg["figure_files"].items():
            assert ("Fig. ED6"+k+" - "+file) in manifest
        pack={k:extract(args.source_dir/file,cfg) for k,file in cfg["figure_files"].items()}
        file="I1_2551.dat"
        assert "Fig. ED6A - I1_2551.dat" in manifest
        for side in [-1,1]:
            for grid in ["coarse","native"]:
                pack[f"A{side}_{grid}"]=extract(args.source_dir/file,cfg,side,grid)
        pack["mirror"]=mirror_extract(args.source_dir/file)
        if args.freeze:write("empirical_extractions.json",pack)
        else:assert equivalent(pack,read("empirical_extractions.json"))
    else:pack=read("empirical_extractions.json")
    out=summarize(pack,cfg)
    if args.check:
        assert equivalent(out,read("results.json"))
        print("3792 eight-detuning spin readouts verified")
    else:write("results.json",out)
