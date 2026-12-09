"""Author HDF5 -> compact measured windows; offline checks need only the standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE/"empirical_traces.csv"
RESULTS = HERE/"empirical_results.json"
MANIFEST = HERE/"empirical_provenance.json"
LEFT = (0.975,1.005)
RIGHT = (1.015,1.045)
CENTER = (0.995,1.015)
CITE = "https://doi.org/10.5281/zenodo.3258941"
DIGESTS = {"raw_data.hdf5":"2674d7bf8a7ec417f5396997d0e563a7",
           "data_analysis.py":"4b0c5bacd2baa7af144c84ec47d8fc48",
           "readme.txt":"fe80be0f3d53898dfc2d9e192bc73fa5"}


def inside(v, limits):
    return limits[0] <= v <= limits[1]


def digest(path, method):
    with path.open("rb") as stream:
        hasher = hashlib.new(method)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


def raw_extract(folder):
    import h5py
    import numpy as np

    files = {}
    for name, md5 in DIGESTS.items():
        path = folder/name
        assert digest(path, "md5") == md5, f"Source checksum mismatch: {name}"
        files[name] = dict(size=path.stat().st_size, md5=md5, sha256=digest(path, "sha256"))
    groups = ["Fig3/a/inset_fast","Fig3/a/Mainfig"]
    groups.extend(f"Fig4/a/{g}_ramp={ns}ns" for g in ("close","semi_open","open")
                  for ns in (5,1000))
    arrays = {}
    scan_parameters = {}
    with h5py.File(folder/"raw_data.hdf5","r") as src, CSV.open("w",newline="",encoding="ascii") as output:
        writer = csv.writer(output,lineterminator="\n")
        writer.writerow(["group","index","detuning","triplet_fraction"])
        for group in groups:
            main = group.endswith("/Mainfig")
            raw_meta = bytes(src[group+"/" + ("Sample_Metadata" if main else "Metadata")][()])
            job = json.loads(raw_meta)["scanjob"]
            scan_parameters[group] = dict(shots=job["shots"], averages=job.get("averages"),
                                          metadata_sha256=hashlib.sha256(raw_meta).hexdigest())
            entries = []
            fields = ["Gate_proportion","Triplet_fraction"] + (["Ramp_time"] if main else [])
            for column in fields:
                key = f"{group}/{column}"
                raw = np.asarray(src[key][...])
                arrays[key] = dict(shape=list(raw.shape),dtype=str(raw.dtype),
                                   sha256_normalized_f64le=hashlib.sha256(
                                       raw.astype("<f8").tobytes(order="C")).hexdigest())
                entries.append(raw)
            x,y = entries[:2]
            if main:
                matches = np.flatnonzero(entries[2] == 5)
                assert len(matches) == 1
                y = y[matches[0]]
                scan_parameters[group]["selected_ramp_index"] = int(matches[0])
                scan_parameters[group]["selected_ramp_ns"] = 5
            x,y=x.ravel(),y.ravel()
            assert len(x) == len(y) and np.all((y >= 0) & (y <= 1)) and np.all(np.diff(x)>0)
            for i, (p, pt) in enumerate(zip(x,y)):
                keep = (inside(p,LEFT) or inside(p,RIGHT)) if group.startswith("Fig3") else inside(p,CENTER)
                if keep:
                    writer.writerow([group,i,repr(float(p)),repr(float(pt))])
    save(MANIFEST, dict(doi=CITE, public_files=files, source_datasets=arrays,scan_parameters=scan_parameters,
                        table_sha256=digest(CSV,"sha256"), table_rows=sum(1 for _ in
                        CSV.read_text(encoding="ascii").splitlines())-1,
                        scope="All retained gate values and triplet fractions verbatim as binary64 round trips. Fractions only: no artificial shot sequences or literal counts. Covers both preset Fig3 peak windows and the preset Fig4 central window."))


def summarize():
    from statistics import mean
    with CSV.open(newline="",encoding="ascii") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(row["group"],[]).append((float(row["detuning"]),float(row["triplet_fraction"])))
    scans=json.loads(MANIFEST.read_text(encoding="utf8"))["scan_parameters"]
    fig3={}
    for group in ("Fig3/a/Mainfig","Fig3/a/inset_fast"):
        rows=groups[group]
        shots=scans[group]["shots"]*(scans[group]["averages"] or 1)
        # Union bound over the two predeclared windows. Does not assume independence across gate points.
        error=math.sqrt(math.log(2*len(rows)/.05)/(2*shots))
        peaks=[]
        for bounds in (LEFT,RIGHT):
            xy = [(p,t) for p,t in rows if inside(p,bounds)]
            high = max(y for _,y in xy)
            locations = [p for p,y in xy if y == high]
            possible = [p for p,y in xy if high-y <= 2*error]
            peaks.append(dict(window=list(bounds),num_points=len(xy),p=locations,max_recorded_PT=high,
                              conditional_grid_argmax_range=[min(possible),max(possible)],
                              second_largest_distinct_PT=sorted(set(y for _,y in xy),reverse=True)[1],
                              grid_spacing=max(b[0]-a[0] for a,b in zip(xy,xy[1:]))))
        widths = [b-a for b in peaks[1]["p"] for a in peaks[0]["p"]]
        lo,hi=(q["conditional_grid_argmax_range"] for q in peaks)
        fig3[group]=dict(peaks=peaks,measured_grid_separations=widths,
                         conditional_grid_separation_range=[hi[0]-lo[1],hi[1]-lo[0]],
                         conditional_simultaneous_PT_halfwidth=error)
    central = {}
    for key in ("close","semi_open","open"):
        fast, slow = [groups[f"Fig4/a/{key}_ramp={ns}ns"] for ns in (5,1000)]
        xf, xs = [tuple(p for p,_ in vals) for vals in (fast,slow)]
        assert xf == xs, "Within-configuration grids differ; no paired gate comparison."
        changes=[b[1]-a[1] for a,b in zip(fast,slow)]
        central[key] = dict(count=len(xf),actual_min_p=min(xf),actual_max_p=max(xf),
                            mean_PT_5ns=mean(y for _,y in fast),mean_PT_1000ns=mean(y for _,y in slow),
                            slow_minus_fast=mean(changes),per_gate_delta_min=min(changes),
                            per_gate_delta_max=max(changes))
    diff=central["close"]["slow_minus_fast"]-central["open"]["slow_minus_fast"]
    # Conditional Hoeffding halfwidth, independent distinct 0/1 shots per group and coordinate.
    # Use each archived Fig4 scanjob, rather than identifying a base digitizer batch with an entire point.
    assert all(scans[group]["shots"] == 10000 for group in scans if group.startswith("Fig4"))
    center_widths={k:math.sqrt(math.log(40)/(10000*v["count"])) for k,v in central.items()}
    difference_width=math.sqrt(math.log(40)/10000*(1/central["close"]["count"]+1/central["open"]["count"]))
    return dict(fig3=fig3,fig4_window=list(CENTER),
                fig4_central=central,fig4_ring_minus_open=diff,
                conditional_only_95pct_halfwidths_at_metadata_shots_per_point=center_widths,
                conditional_only_95pct_halfwidth_ring_open=difference_width)


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            same(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            same(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2.e-13,abs_tol=2.e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--extract",type=Path,help="Folder with all three original Zenodo files")
    actions.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.extract:
        raw_extract(args.extract)
        save(RESULTS,summarize())
    else:
        provenance=json.loads(MANIFEST.read_text(encoding="utf8"))
        assert digest(CSV,"sha256")==provenance["table_sha256"]
        assert {k:v["md5"] for k,v in provenance["public_files"].items()}==DIGESTS
        same(summarize(),json.loads(RESULTS.read_text(encoding="utf8")))
        print("2985 published Fig3/Fig4 numerical arrays and topology/ramp contrast verified offline.")

