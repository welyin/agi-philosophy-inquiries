"""Preselected whole-file height test with source reconstruction and shape certificates."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
previous = runpy.run_path(str(HERE.parent / "3750" / "check.py"))
median = previous["geometric_median"]
rounded = previous["rounded"]

def load(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))

def verify(value, saved, path=""):
    if isinstance(saved,dict):
        assert saved.keys()==value.keys(),path
        for key in saved:
            verify(value[key],saved[key],f"{path}/{key}")
    elif isinstance(saved,list):
        assert len(value)==len(saved),path
        for i,(left,right) in enumerate(zip(value,saved)):
            verify(left,right,f"{path}/{i}")
    elif isinstance(saved,float):
        assert math.isclose(value,saved,rel_tol=5e-9,abs_tol=1e-12),(path,value,saved)
    else:
        assert value==saved,(path,value,saved)

def source_rows(folder,cfg):
    prev = load(cfg["common_model_params"])
    prev["files"] = cfg["files"]
    raw = previous["raw_stats"](folder,prev)
    rows = []
    for x,h,_ in cfg["files"]:
        d = raw[x+"/"+h]
        date = ""
        with (folder/f"Lock-in_data_Lateral_position={x}cm_Height={h}cm.txt").open() as fh:
            for line in fh:
                if line.startswith("% Time:"):
                    date=line.strip()[8:].strip()
                    break
        models={}
        for step in prev["window_intervals"]:
            bins=d[str(step)]["on"]
            for method in ("fixed_decay","linear_baseline","free_complex_pole"):
                vals=[]
                for row in bins:
                    z,p=previous["estimate"](row,prev["mode_ringdown_s"],method)
                    vals.append([row["h"],z.real,z.imag])
                models[str(step)+"_"+method]=vals
        rows.append({"header_clock":date,"span_s":d["span_s"],"on_fraction":d["on_fraction"],"models":models})
    return rounded(rows,12)

def inequalities(height,amp):
    order=np.argsort(-np.array(amp))
    h=np.array(height)[order]
    w=-np.log(np.array(amp)[order])
    n=len(w)
    eye=np.eye(n)
    # A h <= b. The physical lower bound prevents a zero-distance homothetic fit.
    constraint=[-eye[0]]
    rhs=[-0.01]
    for j in range(n-1):
        constraint.append(np.exp((w[j+1]-w[j])/5)*eye[j]-eye[j+1])
        rhs.append(0.)
    for j in range(1,n-1):
        l,r=w[j]-w[j-1],w[j+1]-w[j]
        assert min(l,r)>0
        constraint.append((eye[j]-eye[j-1])*r-(eye[j+1]-eye[j])*l)
        rhs.append(0.)
    return order,h,np.array(constraint),np.array(rhs)

def tolerance(height,amp,e=2.):
    order,h,base,b=inequalities(height,amp)
    n=len(h)
    a=np.zeros((len(base)+2*n,n+1))
    a[:len(base),:n]=base
    a[len(base):len(base)+n,:n]=np.eye(n)
    a[len(base)+n:,:n]=-np.eye(n)
    a[len(base):,-1]=-1.
    upper=np.concatenate((b,h,-h))
    ix=np.array(list(itertools.combinations(range(len(upper)),n+1)))
    aa=a[ix]; bb=upper[ix]
    ok=abs(np.linalg.det(aa))>1e-13
    aa,bb,ix=aa[ok],bb[ok],ix[ok]
    x=np.linalg.solve(aa,bb[...,None])[...,0]
    feasible=(x@a.T<=upper+1e-8).all(axis=1)
    ii=np.flatnonzero(feasible)
    assert len(ii)
    tmin=x[ii,-1].min()
    # Require matching dual multipliers, so this is a lower bound as well as
    # a candidate displacement. Source heights are only precise to cited digits.
    optimum=ii[x[ii,-1]<tmin+1e-8]
    obj=np.zeros(n+1);obj[-1]=1.
    for i in optimum:
        dual=np.linalg.solve(aa[i].T,-obj)
        if dual.min()>-1e-8 and abs(-dual@bb[i]-tmin)<1e-7:
            break
    else:
        raise ValueError("missing dual certificate")
    witness=np.empty(n)
    witness[order]=x[i,:n]
    common=[-e,e]
    for slope,gap in zip(base.sum(axis=1),b-base@h):
        if abs(slope)<1e-13:
            if gap < -1e-10:
                common=None
                break
        elif slope>0:
            common[1]=min(common[1],gap/slope)
        else:
            common[0]=max(common[0],gap/slope)
    if common and common[0]>common[1]+1e-9:
        common=None
    return {"nominal_satisfies":bool(np.all(base@h<=b+1e-10)),
        "allowed_common_offset_in_box_cm":common,
        "independent_minimum_max_shift_cm":float(tmin),
        "fits_independent_box":bool(tmin<=e+1e-8),"witness_heights_cm":witness.tolist(),
        "dual_certified_lower_bound_cm":float(-dual@bb[i])}

def shape_band(h,a,b,target,independent):
    aa,bb=h[a],h[b]
    # Supersets for free per-run coordinates; intersect only necessary bands.
    # The same common shift cancels in interpolation weights.
    if independent:
        configurations=list(itertools.product((-2.,2.),repeat=3))
    else:
        configurations=[(0.,0.,0.)]
    lams=[]; r0=[]; r1=[]
    for da,db,dh in configurations:
        lo,hi,x=aa+da,bb+db,h[target]+dh
        lams.append((x-lo)/(hi-lo))
        r0.append((lo/x)**5);r1.append((hi/x)**5)
    return min(lams),max(lams),min(r0),max(r0),min(r1),max(r1)

def band(height,amps,anchors,i,free=False):
    a,b=anchors
    l,u,r0lo,r0hi,r1lo,r1hi=shape_band(height,a,b,i,free)
    lower=max(amps[a]*min(1,r0lo),amps[b]*min(1,r1lo))
    upper=min(amps[a]*max(1,r0hi),amps[b]*max(1,r1hi))
    ratio=amps[b]/amps[a]
    assert ratio<1
    if l>=0:
        upper=min(upper,amps[a]*ratio**min(l,1))
    elif u<=0:
        lower=max(lower,amps[a]*ratio**u)
    return {"necessary_lower":lower,"necessary_upper":upper,"empty":bool(lower>upper),
        "lambda_bounds":[l,u],"measured_amplitude":amps[i]}

def kernel(h_cm,r_cm,x_cm):
    theta=np.arange(8192)*2*np.pi/8192
    x=x_cm-r_cm*np.sin(theta)
    z=h_cm+r_cm-r_cm*np.cos(theta)
    force=z/(z*z+x*x)**1.5
    # All three equally spaced masses add in the third harmonic.
    return 6*np.mean(force*np.exp(-3j*theta))

def amplitude_phase(z):
    return [float(abs(z)),float(np.angle(z,deg=True))]

def pairwise_amplitude_error(height, amp, delta, separate):
    """Necessary equal half-width in log amplitude, allowing bounded heights."""
    minimum, pair = 0., None
    for i,j in itertools.permutations(range(len(height)),2):
        if amp[i] <= amp[j]:
            continue
        lo,hi=height[i],height[j]
        factors=([(hi+delta)/(lo-delta)] if separate else
                 [(hi+s)/(lo+s) for s in (-delta,delta)])
        # If every possible position orders these two sites the wrong way,
        # monotonicity alone already bounds the true amplitude ratio by one.
        log_cap=5*math.log(max([1.]+factors))
        need=.5*(math.log(amp[i]/amp[j])-log_cap)
        if need>minimum:
            minimum, pair=need,[lo,hi]
    return {"log_error_floor_per_amplitude":minimum,
            "upward_fractional_halfwidth_floor":math.expm1(minimum),"pair_cm":pair}

def calculate(cfg):
    h=cfg["heights_cm"]; anchors=cfg["anchor_indices"]; held=cfg["heldout_indices"]
    first,last=anchors
    stats=cfg["hourly"]; variants={}
    primary="105_fixed_decay"
    def estimates(model,part=None):
        out=[]
        for stat in stats:
            a=np.array(stat["models"][model])
            if part is not None:
                midpoint=stat["span_s"]/7200
                a=a[(a[:,0]+.5<midpoint) if part==0 else (a[:,0]+.5>=midpoint)]
            assert len(a)
            out.append(median(a[:,1]+1j*a[:,2]))
        return np.array(out)
    zb=estimates(primary); amp=abs(zb)
    keys=list(stats[0]["models"])
    for key in keys+["first_half","second_half"]:
        z=estimates(key) if key in keys else estimates(primary,int(key=="second_half"))
        all_fit=tolerance(h,abs(z))
        anchor_fit=tolerance([h[i] for i in anchors],abs(z[anchors]))
        variants[key]={"relative":[amplitude_phase(v/z[first]) for v in z],
                      "minimum_cm_all":all_fit["independent_minimum_max_shift_cm"],
                      "minimum_cm_anchors":anchor_fit["independent_minimum_max_shift_cm"]}
    geo={"anchors_only":tolerance([h[i] for i in anchors],amp[anchors]),"all_five":tolerance(h,amp),
         "amplitude_error_lower_bounds":{key:pairwise_amplitude_error(h,amp,d,separate)
            for key,d,separate in [("nominal",0.,False),("common_2cm",2.,False),("separate_2cm",2.,True)]}}
    for i in held:
        idx=anchors+[i]
        geo[str(h[i])]={"necessary_nominal_band_uV_s":band(h,amp,anchors,i),
            "necessary_independent_box_band_uV_s":band(h,amp,anchors,i,True),
            "three_joint":tolerance([h[j] for j in idx],amp[idx])}
    candidates={"far_field":[v**-5 for v in h]}
    for radius in cfg["radii_cm"]:
        for offset in [0,cfg["selected_horizontal_cm"]]:
            candidates[f"R{radius}_x{offset}"]=[kernel(v,radius,offset) for v in h]
    reports={}
    for name,kn in candidates.items():
        k=np.array(kn)/kn[first]
        gain=(zb[first]-zb[last])/(k[first]-k[last])
        bg=zb[first]-gain*k[first]
        y=gain*k+bg
        raw=zb[first]*k
        reports[name]={"complex_background_uV_s":[bg.real,bg.imag],"positive_source_calibrated_at_lower_only":{
            "anchor_high_and_heldout_residual_over_low":[abs(zb[i]-raw[i])/amp[first] for i in [last]+held]},
            "heldout_prediction_amp_phase":[amplitude_phase(y[i]) for i in held],
            "heldout_residual_over_low":[abs(zb[i]-y[i])/amp[first] for i in held],
            "rms_heldout_residual_over_low":float(np.sqrt(np.mean(abs(zb[held]-y[held])**2))/amp[first])}
    return rounded({"heights_cm":h,"heldout_cm":[h[j] for j in held],
        "primary_amplitude_phase_uV_s_deg":[amplitude_phase(v) for v in zb],
        "hours_used":[len(s["models"][primary]) for s in stats],
        "geometry_constraints":geo,"method_and_half_runs":variants,"two_anchor_competitors":reports},9)

if __name__=="__main__":
    argv=argparse.ArgumentParser()
    argv.add_argument("--check",action="store_true")
    argv.add_argument("--source-dir",type=Path)
    args=argv.parse_args()
    cfg=load("inputs.json")
    if args.source_dir:
        src=source_rows(args.source_dir,cfg)
        if args.check:
            verify(src,cfg["hourly"])
            cfg["hourly"]=src
        else:
            cfg["hourly"]=src
            (HERE/"inputs.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    result=calculate(cfg)
    if args.check:
        verify(result,load("results.json"))
        print("PASS 3751 signed height holdouts, shared and separate offset certificates")
    else:
        (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
