"""Rebuild per-hour sufficient statistics from the author's five dev1316 text files."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent


def rounded(x, digits=10):
    if isinstance(x,dict):
        return {k:rounded(v,digits) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [rounded(v,digits) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(f"{x:.{digits}g}")
    if isinstance(x,np.integer):
        return int(x)
    return x


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")


def pack(mat):
    return [[float(mat[i,j].real),float(mat[i,j].imag) if i!=j else 0.]
            for i in range(len(mat)) for j in range(i,len(mat))]


def unpack(vals):
    mat=np.zeros((5,5),dtype=complex)
    i,j=np.triu_indices(5); mat[i,j]=[complex(*entry) for entry in vals]
    mat[j,i]=mat[i,j].conj()
    return mat


def compress_blocks(t,z,u,r,step,cfg):
    out={"on":[],"off_virtual":[]}
    bins={"on":{},"off_virtual":{}}
    for start in range(0,len(t)-step,step):
        seg=slice(start,start+step+1)
        w=t[seg]; dt=np.diff(w); duration=w[-1]-w[0]
        if dt.max()>cfg["maximum_contiguous_gap_s"]:
            continue
        if r[seg].min()>=cfg["reference_on_min_V"]:
            tag="on"; ref=u[seg]
        elif r[seg].max()<=cfg["reference_weak_max_V"]:
            tag="off_virtual"
            ref=np.exp(2j*np.pi*cfg["free_reference_test_mHz"]*w/1000)
        else:
            continue
        def mean(values):
            return np.sum(dt*(values[1:]+values[:-1])/2)/duration
        mid=(w[0]+w[-1])/2
        enddiff=(z[start+step]-z[start])/duration
        bins[tag].setdefault(int(mid//3600),[]).append((mid,mean(z[seg]),mean(ref),enddiff,duration))
    for tag,hours in bins.items():
        for h,rows in hours.items():
            clock,signal,ref,deriv,durations=np.array(rows).T
            exposure=durations.real.sum()
            if exposure<3600*cfg["minimum_hour_coverage"]:
                continue
            clock=clock.real
            tc=clock-clock.mean()
            drift=float(tc@(np.unwrap(np.angle(signal))-np.unwrap(np.angle(signal)).mean())/(tc@tc))
            cols=np.column_stack((np.ones(len(rows)),ref,(signal-signal.mean())/1000,tc/3600,deriv))
            mat=cols.conj().T@cols/len(rows)
            out[tag].append({"h":h,"s":exposure,"segments":len(rows),"omega":drift,"gram":pack(mat)})
    return out


def raw_stats(folder,inputs):
    collected={}
    for x,height,md5 in inputs["files"]:
        name=f"Lock-in_data_Lateral_position={x}cm_Height={height}cm.txt"
        path=folder/name
        with path.open("rb") as src:
            assert hashlib.file_digest(src,"md5").hexdigest()==md5
        raw=np.loadtxt(path,comments="%",delimiter=";")
        streams=np.split(raw,np.where(np.diff(raw[:,0])<0)[0]+1)
        assert len(streams)==9
        t=streams[1][:,0]
        assert all(np.array_equal(t,streams[i][:,0]) for i in (1,2,4,5,7,8))
        v=[s[:,1] for s in streams]
        assert np.max(abs(v[7]-v[8]))<1e-5 and abs(v[7][0]-26.6992698)<1e-6
        t=t-t[0]; z=v[1]*1e6*np.exp(1j*np.deg2rad(v[4])); u=np.exp(1j*np.deg2rad(v[5]))
        dt=np.diff(t)
        working=(v[2][:-1]>.015)&(v[2][1:]>.015)&(dt<.6)
        detune=np.angle(u[1:]*u[:-1].conj())[working].sum()/(2*np.pi*dt[working].sum())*1000
        desc={"n":len(t),"n_all_streams":[len(s) for s in streams],"span_s":t[-1],"gap_count":int(np.sum(dt>.6)),
              "median_R3_V":np.median(v[2]),"on_fraction":np.mean(v[2]>.015),
              "weak_fraction":np.mean(v[2]<.002),"on_reference_offset_mHz":detune,
              "lock_frequency_Hz":v[7][0]}
        for step in inputs["window_intervals"]:
            desc[str(step)]=compress_blocks(t,z,u,v[2],step,inputs)
        collected[f"{x}/{height}"]=desc
    return rounded(collected,12)


def estimate(row,tau,model):
    g=unpack(row["gram"])
    if model=="free_complex_pole":
        coef=np.linalg.solve(g[:3,:3],g[:3,4])
        return coef[1],coef[2]/1000
    pole=-1/tau+1j*row["omega"]
    ids=[0,1,3] if model=="linear_baseline" else [0,1]
    target=g[ids,4]-1000*pole*g[ids,2]
    beta=np.linalg.solve(g[np.ix_(ids,ids)],target)[1]
    return beta,pole


def geometric_median(z):
    centre=complex(np.mean(z))
    for _ in range(512):
        d=np.maximum(abs(z-centre),1e-12)
        new=np.sum(z/d)/np.sum(1/d)
        if abs(new-centre)<1e-12:
            return new
        centre=new
    return centre


def polar(z):
    return {"amplitude_uV_s":abs(z),"phase_deg":np.angle(z,deg=True)}


def describe(values):
    z=np.array(values,dtype=complex)
    mid=geometric_median(z)
    info={"hours":len(z),"mean":polar(np.mean(z)),"geometric_median":polar(mid),
          "block_amplitude_range":[abs(z).min(),abs(z).max()],
          "median_radial_deviation_uV_s":np.median(abs(z-mid))}
    if len(z)>2:
        leaves=[geometric_median(np.delete(z,k)) for k in range(len(z))]
        info["leave_one_hour_max_angle_change_deg"]=max(abs(np.angle(v/mid,deg=True)) for v in leaves)
    return info


def calc(comp,inputs):
    ans={}; tau=inputs["mode_ringdown_s"]; primary={}; means={}
    for position,data in comp.items():
        ans[position]={}
        for step in inputs["window_intervals"]:
            rows=data[str(step)]["on"]
            for model in ["fixed_decay","linear_baseline","free_complex_pole"]:
                fitted=[estimate(r,tau,model) for r in rows]
                drive=np.array([b for b,_ in fitted])
                ans[position][f"{step}_{model}"]=describe(drive)
                if step==105 and model=="fixed_decay":
                    primary[position]=geometric_median(drive)
                    means[position]=drive.mean()
                    ans[position]["hourly_on"]=[{"hour":r["h"],**polar(b)} for r,(b,_) in zip(rows,fitted)]
                if model=="free_complex_pole" and step==105:
                    ans[position]["unrestricted_decay_real_s_inv_range"]=[
                        f(row[1].real for row in fitted) for f in (min,max)]
        weak=data["105"]["off_virtual"]
        ans[position]["weak_reference_virtual_clock"]=[
            {"hour":row["h"],**polar(estimate(row,tau,"fixed_decay")[0])} for row in weak]
    low="-3/48,1"; high="-3/57,1"
    for label,locations in [("geometric_median",primary),("complex_mean",means)]:
        ans[label+"_position_comparison"]={
            k:{"relative_amplitude":abs(b/locations[low]),"relative_phase_deg":np.angle(b/locations[low],deg=True)}
            for k,b in locations.items()}
    def complex_from(report):
        return report["amplitude_uV_s"]*np.exp(1j*np.deg2rad(report["phase_deg"]))
    variants=[]
    for step in inputs["window_intervals"]:
        for model in ["fixed_decay","linear_baseline","free_complex_pole"]:
            key=f"{step}_{model}"
            ratio=complex_from(ans[high][key]["geometric_median"])/complex_from(ans[low][key]["geometric_median"])
            variants.append(ratio)
    ans["height_nine_model_sensitivity"]={"amplitude_ratio":[min(abs(z) for z in variants),max(abs(z) for z in variants)],
                "phase_deg":[min(np.angle(z,deg=True) for z in variants),max(np.angle(z,deg=True) for z in variants)]}
    def three_hour_means(position):
        groups={}
        for row in ans[position]["hourly_on"]:
            groups.setdefault(row["hour"]//3,[]).append(complex_from(row))
        return [np.mean(v) for v in groups.values() if len(v)==3]
    block_ratios=[a/b for a in three_hour_means(high) for b in three_hour_means(low)]
    ans["height_three_hour_blocks"]={
        "observed_combinations":len(block_ratios),
        "amplitude_range":[min(abs(z) for z in block_ratios),max(abs(z) for z in block_ratios)],
        "phase_range_deg":[min(np.angle(z,deg=True) for z in block_ratios),max(np.angle(z,deg=True) for z in block_ratios)]}
    return rounded(ans,8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-dir",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    cfg=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    path=ROOT/"hourly_stats.json"
    comp=raw_stats(args.source_dir,cfg) if args.source_dir else json.loads(path.read_text(encoding="utf-8"))
    if args.source_dir and not args.check:
        save(path,comp)
    result=calc(comp,cfg)
    out=ROOT/"results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
        print("3750: OK"+(" [five source files]" if args.source_dir else " [hourly equations]"))
    else:
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
