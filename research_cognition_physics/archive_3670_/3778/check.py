"""Transfer mechanical frequency features to spin-readout field sweeps."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_table(path):
    data = path.read_bytes()
    lines = data.decode("utf-8-sig").splitlines()
    x = np.fromstring(lines[2],sep=" ")
    matrix = np.loadtxt(lines[3:])
    if matrix.shape[1] != len(x)+1 or not np.isfinite(matrix).all():
        raise ValueError("invalid experimental grid")
    return x, matrix[:,0], matrix[:,1:]*1.e12, hashlib.sha256(data).hexdigest()


def shape_scores(field, currents, frac, field_range, max_shift, ref_mode="both"):
    order=np.argsort(field)
    field,currents=field[order],currents[order]
    k = max(1,int(np.floor(currents.shape[1]*frac)))
    if ref_mode=="low_column":
        ref = currents[:,:k].mean(axis=1)
    elif ref_mode=="high_column":
        ref = currents[:,-k:].mean(axis=1)
    else:
        ref = np.column_stack((currents[:,:k],currents[:,-k:])).mean(axis=1)
    chosen=np.flatnonzero((field>=field_range[0]) & (field<=field_range[1]))
    step=float(np.median(np.diff(field)))
    assert np.allclose(np.diff(field),step)
    nshift=int(np.floor(max_shift/step+1.e-8))
    assert chosen[0]>=nshift and chosen[-1]+nshift<len(field)
    measured=currents[chosen].copy()
    measured-=measured.mean(axis=0)
    scores=[]
    for j in range(-nshift,nshift+1):
        template=ref[chosen+j].copy()
        template-=template.mean()
        gain=template @ measured / (template @ template)
        errors=measured-template[:,None]*gain[None,:]
        scores.append(np.sqrt(np.mean(errors**2,axis=0)))
    return np.min(scores,axis=0)


def small(values):
    return [float(format(v,".8g")) for v in values]


def released_file(folder, panel, name):
    for path in (folder/name, folder/panel/name, folder/"data"/panel/name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{panel}/{name} was not found in {folder}")


def extract(d,folder):
    gate,fhz,amperes,mhash = read_table(released_file(folder,"Figure 1",d["mechanical_file"]))
    off=amperes-np.median(amperes,axis=0)
    out={"mechanical":{"sha256":mhash,"grid_MHz":small(fhz*1.e-6),
                       "rms_pA":small(np.sqrt(np.mean(off**2,axis=1))),
                       "gates":[float(gate.min()),float(gate.max()),len(gate)]}}
    # Additional sensitivity to the chosen detuning window; no refitting of spin data.
    windows = []
    for low,high in [(-5,5),(5.5,12),(12.5,20),(20.5,30)]:
        ok=(gate>=low) & (gate<=high)
        profile=np.sqrt(np.mean(off[:,ok]**2,axis=1))
        windows.append({"detuning_window":[low,high],"peak_MHz":float(fhz[np.argmax(profile)]*1.e-6)})
    out["mechanical"]["detuning_sensitivity"]=windows
    for key in ("weak","strong"):
        freq,b,amp,digest=read_table(released_file(folder,"Figure 2",d[key+"_file"]))
        entry={"sha256":digest,"grid_MHz":small(freq),"field_mT":[float(b.min()),float(b.max()),len(b)]}
        for label,max_shift,mode in (("rms_pA",d["template_shift_limit_mT"],"both"),
                                    ("unshifted_pA",0,"both"),
                                    ("first_edge_pA",d["template_shift_limit_mT"],"low_column"),
                                    ("last_edge_pA",d["template_shift_limit_mT"],"high_column")):
            entry[label]=small(shape_scores(b,amp,d["baseline_edge_fraction"],d["B_fit_mT"],max_shift,mode))
        out[key]=entry
    return out


def bands(entry,d):
    f=np.array(entry["grid_MHz"])
    y=np.array(entry["rms_pA"])
    top=int(np.argmax(y))
    def selected(frac):
        indices=np.argsort(f)
        groups=[]
        for pos in np.split(indices,np.where(np.diff((y[indices]>=frac*y[top]).astype(int))!=0)[0]+1):
            if len(pos) and y[pos[0]]>=frac*y[top]:
                groups.append([float(f[pos[0]]),float(f[pos[-1]])])
        return groups
    rec={"frequency_MHz":float(f[top]),"maximum_pA":float(y[top]),
         "at_edge":bool(f[top] in (f.max(),f.min())),"median_pA":float(np.median(y)),
         "half_peak_bands_MHz":selected(d["half_maximum"]),"quarter_peak_bands_MHz":selected(d["quarter_maximum"])}
    for variant in ("unshifted_pA","first_edge_pA","last_edge_pA"):
        if variant in entry:
            rec[variant+"_max_at_MHz"]=float(f[np.argmax(entry[variant])])
    return rec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-dir",type=Path)
    args=parser.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    fp=HERE/"published_features.json"
    if args.source_dir:
        source=extract(d,args.source_dir)
        if args.check:
            assert source==json.loads(fp.read_text(encoding="utf8")), "raw features differ"
        else:
            fp.write_text(json.dumps(source,indent=2)+"\n",encoding="utf8")
    features=json.loads(fp.read_text(encoding="utf8"))
    out={k:bands(entry,d) for k,entry in features.items()}
    out["strong_minus_mechanical_peak_MHz"]=round(out["strong"]["frequency_MHz"]-out["mechanical"]["frequency_MHz"],6)
    out["strong_over_weak_max_shape"]=round(out["strong"]["maximum_pA"]/out["weak"]["maximum_pA"],7)
    out["mechanical"]["detuning_sensitivity"]=features["mechanical"]["detuning_sensitivity"]
    ftrain = dict(zip(features["mechanical"]["grid_MHz"],features["mechanical"]["rms_pA"]))
    fstrong = dict(zip(features["strong"]["grid_MHz"],features["strong"]["rms_pA"]))
    common = sorted(set(ftrain) & set(fstrong))
    best = max(common,key=ftrain.get)
    out["common_grid_MHz"] = common
    out["best_direct_frequency_on_common_grid"] = {"frequency_MHz":best,"mechanical_rms_pA":ftrain[best],
        "strong_spin_shape_pA":fstrong[best],"strong_spin_fraction_of_its_measured_max":round(fstrong[best]/out["strong"]["maximum_pA"],8)}
    direction=(features["weak"]["grid_MHz"][0],features["weak"]["grid_MHz"][-1])
    out["stored_drive_frequency_column_endpoints_MHz"]=list(direction)
    rp=HERE/"results.json"
    if args.check:
        assert out==json.loads(rp.read_text(encoding="utf8"))
        print("3778 signed source grids and spin-shape frequency transfer checked" if args.source_dir else "3778 archived frequency features checked")
    else:
        rp.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
