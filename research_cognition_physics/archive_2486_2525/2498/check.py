"""Cross-power location holdout from the original WITec Raman counts; no plot data."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import re

import numpy as np


HERE=Path(__file__).resolve().parent
ID_SETS={"low":[11,24], "anchor_day":[16,17], "blind_day":[1000,1003]}
POSITIONS=np.arange(10,501,10)
HOLD=np.array([50,150,200])


def tags(blob):
    i=0
    while i<len(blob):
        word,size=struct.unpack_from("<II",blob,i)
        if word>>16:
            n=word>>16
            assert 1<=n<=4
            yield word&65535,blob[i+4:i+4+n]
            i+=8
        else:
            yield word,blob[i+8:i+8+size]
            i+=8+((size+7)//8)*8
    assert i==len(blob)


def numeric(matrix):
    items=list(tags(matrix))
    shape=np.frombuffer(items[1][1],dtype="<i4")
    kind,val=items[3]
    types={1:"i1",2:"u1",3:"<i2",4:"<u2",5:"<i4",6:"<u4",7:"<f4",9:"<f8"}
    return np.frombuffer(val,dtype=types[kind]).reshape(tuple(shape),order="F")


def load_line(directory,num):
    marker=f"{num:03}"
    path=directory/f"2498_line_{marker}.mat"
    if not path.is_file():
        path=directory/f"Line_{marker}_Spec.Data 1.mat"
    raw=path.read_bytes()
    assert raw[126:128]==b"IM"
    ((kind,blob),)=tags(raw[128:])
    assert kind==14
    t=list(tags(blob))
    assert t[3][1]==b"dataset"
    wid=int.from_bytes(t[4][1],"little")
    fields=t[5][1]
    keys=[fields[i:i+wid].split(b"\0")[0].decode() for i in range(0,len(fields),wid)]
    attrs=dict(zip(keys,t[6:]))
    cells=list(tags(attrs["axisscale"][1]))[3:]
    axis=numeric(cells[1][1]).ravel(order="F")
    counts=numeric(attrs["data"][1])
    assert axis.shape==(1024,) and counts.shape==(25,1024)
    return hashlib.sha256(raw).hexdigest(),axis,counts


def source_metadata(directory,num):
    marker=f"{num:03}"
    path=directory/f"2498_info_{marker}.txt"
    if not path.is_file():
        path=directory/f"Line_{marker} Information.txt"
    b=path.read_bytes()
    t=b.decode("latin-1")
    def vector(key):
        v=re.search(r"(?m)^"+key+r" Point[^:]*:\s*\(([^)]+)\)",t)
        assert v
        return [float(a) for a in v.group(1).split(",")]
    def line(key):
        return re.search(r"(?m)^"+key+r":\s*([^\r\n]+)",t).group(1).strip()
    delta=np.array(vector("End"))-np.array(vector("Start"))
    return {"sha256":hashlib.sha256(b).hexdigest(),"date":line("Date"),
            "number_of_points":int(line("Number of Points")),
            "number_of_accumulations":int(line("Number Of Accumulations")),
            "command_vector_um":delta.tolist()}


def extract(directory):
    hashes={}
    hashes["000"],axis,_=load_line(directory,0)
    # Preserve the entire author's search window and two outside bins on each side.
    ix=np.nonzero(abs(axis-505)<20)[0]
    idx=np.arange(ix.min()-2,ix.max()+3)
    obs={}
    for name,ids in ID_SETS.items():
        pairs=[]
        for num in ids:
            dig,a,mat=load_line(directory,num)
            hashes[f"{num:03}"]=dig
            assert np.allclose(a,axis,atol=1e-9,rtol=0)
            pairs.append(mat[:,idx])
        obs[name]=np.concatenate(pairs)[::-1].tolist()
    meta={k:source_metadata(directory,int(k)) for k in hashes if k!='000'}
    assert all(m['number_of_points']==25 for m in meta.values())
    assert all(m['command_vector_um']==([140.,200.,0.] if int(k)>=1000 else [200.,150.,0.]) for k,m in meta.items())
    return {"metadata_by_line":meta, "publication":"https://doi.org/10.1063/5.0040733", "license":"CC BY 4.0; original Pottier et al.; extracted search-window bins and line-peak holdout by this project",
            "source":"https://zenodo.org/records/4629592","numbers_in_authors_analyse_m":ID_SETS,
            "sha256_original_by_line":hashes,"nominal_points_um":POSITIONS.tolist(),
            "powers_mW_before_common_0p97_window_factor":[7.5,15.,15.],
            "dec14_steps_xy_um":[200,150],"dec15_steps_xy_um":[140,200],
            "reference_anchor_nominal_um":100,"heldout_nominal_um":HOLD.tolist(),
            "wavenumbers_cm_inverse":axis[idx].tolist(),"original_channel_zero_based":idx.tolist(),
            "intensities_by_increasing_nominal_position":obs,
            "source_scope":"Two 25-position scans per power. Three groups dated 2015-12-14, 2015-12-14, 2015-12-15. Dec14 two accumulations, Dec15 ten. Numbers are recorded spectrometer bins. Coordinates follow the authors' processing; stage vectors are from the metadata."}


def lineshifts(axis,counts,use_vertex=True):
    valid=np.flatnonzero(abs(axis-505)<20)
    out=[]
    for row in counts:
        j=valid[np.argmax(row[valid])]
        assert j>1 and j<len(axis)-2
        ans=axis[j]
        if use_vertex:
            u=axis[j-1:j+2]-axis[j]
            a,b,_=np.linalg.solve(np.array([u*u,u,np.ones(3)]).T,row[j-1:j+2])
            if a<0 and u.min()<=-b/(2*a)<=u.max():
                ans-=b/(2*a)
        out.append(ans)
    return np.array(out)


def falling_isotonic(y):
    # Equal-weight PAVA for the low-power calibration only.
    val,weights=[],[]
    for z in y:
        val.append(float(z));weights.append(1)
        while len(val)>=2 and val[-2]<val[-1]:
            a,b=weights[-2:]
            val[-2:]=[(a*val[-2]+b*val[-1])/(a+b)]
            weights[-2:]=[a+b]
    return np.repeat(val,weights)


def inverse_ranges(y,targets):
    # Exact inverse on each linearly interpolated segment of the PAVA calibration.
    intervals=[]
    for value in targets:
        assert y[-1]<=value<=y[0]
        hit=np.flatnonzero(np.isclose(y,value,atol=1e-10,rtol=0))
        if hit.size:
            intervals.append([float(POSITIONS[hit[0]]),float(POSITIONS[hit[-1]])])
        else:
            right=int(np.flatnonzero(y<value)[0]); left=right-1
            x=POSITIONS[left]+(value-y[left])*(POSITIONS[right]-POSITIONS[left])/(y[right]-y[left])
            intervals.append([float(x),float(x)])
    return np.array(intervals)


def evaluate(data,subpixel):
    axis=np.array(data["wavenumbers_cm_inverse"])
    peaks={name:lineshifts(axis,np.array(batch),subpixel)
           for name,batch in data["intensities_by_increasing_nominal_position"].items()}
    L=falling_isotonic(peaks["low"])
    x0=data["reference_anchor_nominal_um"]
    i0=np.flatnonzero(POSITIONS==x0).item()
    anchor_range=inverse_ranges(L,np.array([peaks["anchor_day"][i0]]))[0]-2*x0
    offset=float(np.mean(anchor_range))
    select=np.searchsorted(POSITIONS,HOLD)
    blind=peaks["blind_day"][select]
    ranges=inverse_ranges(L,blind)
    equiv=ranges.mean(axis=1)
    offset_ranges=ranges-2*HOLD[:,None]
    offset_left,offset_right=max(offset_ranges[:,0]),min(offset_ranges[:,1])
    predict_low=2*HOLD+offset
    assert np.all((predict_low>=POSITIONS.min())&(predict_low<=POSITIONS.max()))
    spectral_prediction=np.interp(predict_low,POSITIONS,L)
    locations=(equiv-offset)/2
    fitted_offsets=equiv-2*HOLD
    best_offset=(max(fitted_offsets)+min(fitted_offsets))/2
    factor=np.hypot(*data["dec15_steps_xy_um"])/np.hypot(*data["dec14_steps_xy_um"])
    spacing=(equiv[-1]-equiv[0])/2
    return {"effective_offset_um_from_dec14_anchor":offset,
            "source_peak_band_cm_inverse":[float(x) for x in [min(axis),max(axis)]],
            "max_low_isotonic_adjust_cm_inverse":float(max(abs(L-peaks["low"]))),
            "blind_nominal_um":HOLD.tolist(),"predicted_peak_cm_inverse":spectral_prediction.tolist(),
            "blind_measured_peak_cm_inverse":blind.tolist(),
            "observed_Stokes_peak_energy_meV":(blind*(6.62607015e-34*299792458*100*1000/1.602176634e-19)).tolist(),
            "dec14_repeat_same_sites_cm_inverse":peaks["anchor_day"][select].tolist(),
            "spectral_error_measured_minus_pred_cm_inverse":(blind-spectral_prediction).tolist(),
            "blind_inferred_position_um":locations.tolist(),
            "blind_position_error_um":(locations-HOLD).tolist(),
            "blind_position_rmse_um":float(np.sqrt(np.mean((locations-HOLD)**2))),
            "equal_low_positions_um":equiv.tolist(),
            "anchor_permitted_offsets_um":anchor_range.tolist(),
            "blind_equivalent_low_position_intervals_um":ranges.tolist(),
            "blind_constant_offset_intersection_um":([float(offset_left),float(offset_right)] if offset_left<=offset_right else None),
            "sharp_minimax_high_position_mismatch_permitting_all_plateaus_um":float(max(0.,offset_left-offset_right)/4),
            "best_possible_constant_offset_on_blind_um":float(best_offset),
            "minimax_center_selection_position_miss_um":float(np.ptp(fitted_offsets)/4),
            "blind_50_to_200_span_from_spectral_differences_um":float(spacing),
            "nominal_50_to_200_span_um":150.,
            "stage_scan_vector_norm_ratio_dec15_over_dec14":float(factor),
            "same_half_scan_50_to_200_commanded_vector_span_um":float(150*factor),
            "same_half_scan_50_to_200_span_residual_vs_vector_um":float(spacing-150*factor),
            "midpoint_inversion_floor_if_stage_vector_scale_adopted_um":float(np.ptp(equiv-2*factor*HOLD)/4),
            "published_full_data_offset40_spectral_predictions_cm_inverse":np.interp(2*HOLD+40,POSITIONS,L).tolist()}


def dump(x):
    def rnd(v):
        if isinstance(v,dict): return {k:rnd(q) for k,q in v.items()}
        if isinstance(v,list): return [rnd(q) for q in v]
        return round(v,9) if isinstance(v,float) else v
    return (json.dumps(rnd(x),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-dir",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    inp=HERE/"inputs.json"
    if args.source_dir:
        raw=extract(args.source_dir)
        text=json.dumps(raw,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
        if args.write: inp.write_bytes(text)
        if args.check: assert inp.read_bytes()==text
    else:raw=json.loads(inp.read_text(encoding="utf-8"))
    result=dump({"subpixel_three_bin_parabola":evaluate(raw,True),"raw_peak_bin_sensitivity":evaluate(raw,False)})
    if args.write:(HERE/"results.json").write_bytes(result)
    if args.check:assert (HERE/"results.json").read_bytes()==result
    print(hashlib.sha256(result).hexdigest()[:12])
