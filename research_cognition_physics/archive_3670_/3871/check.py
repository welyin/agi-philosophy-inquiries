"""Compare independent atom and photon resonance fits from the authors' vector source."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def verify_source(archive, cfg):
    """Optional provenance check. Parse placement commands without rendering."""
    import pdfplumber
    from pypdf import PdfReader

    with tarfile.open(archive) as tar:
        raw = tar.extractfile(cfg["source_file"]).read()
    assert hashlib.sha256(raw).hexdigest() == cfg["source_sha256"]
    page = PdfReader(io.BytesIO(raw)).pages[0]
    ops = page.get_contents().operations
    groups = []
    group = None
    for i, (args, op) in enumerate(ops):
        if op == b"Do" and str(args[0]) == "/M0":
            placement, operator = ops[i-1]
            assert operator == b"cm" and placement[:4] == [1,0,0,1]
            if group is None:
                group = []
                groups.append(group)
                x = y = 0
            x += float(placement[-2])
            y += float(placement[-1])
            group.append([round(x,5),round(y,5)])
        if op == b"Q":
            group = None
    assert [len(v) for v in groups] == [14,12,7,11,13,5,1,1,1,1]
    assert cfg["source_marker_groups"] == groups[:6]
    axis = cfg["ticks_pdf_units"]
    bars = cfg["ordered_most_discrepant_vertical_bars_in_pdf_points"]
    with pdfplumber.open(io.BytesIO(raw)) as source:
        lines = source.pages[0].lines
        for key in ("x0", "x1"):
            assert any(abs(v["x0"]-axis[key]) < 1e-7 and v["width"] < 1e-7
                       and abs(v["y0"]-axis["y0"]) < 1e-7 for v in lines)
        assert any(abs(v["x0"]-axis["x0"]) < 1e-7 and v["height"] < 1e-7
                   and abs(v["y0"]-axis["y_10kHz"]) < 1e-7 for v in lines)
        pair = [[v["y0"],v["y1"]] for v in lines
                if abs(v["x0"]-bars["x"]) < 1e-7 and v["width"] < 1e-7]
        np.testing.assert_allclose(pair,[bars["atom_y"],bars["photon_y"]],atol=1e-7,rtol=0)


def scaled_points(cfg):
    axis = cfg["ticks_pdf_units"]
    affine_offset = np.array([axis["x0"],axis["y0"]])
    affine_scale = np.array([axis["x1"]-axis["x0"],(axis["y_10kHz"]-axis["y0"])/10])
    return {key:(np.array(group)-affine_offset)/affine_scale
            for key, group in zip(cfg["source_order"],cfg["source_marker_groups"],strict=True)}


def match(atom, photon):
    matches = []
    for p, fa in atom:
        selected = np.flatnonzero(np.abs(photon[:,0]-p) < 1e-6)
        assert len(selected) < 2
        if len(selected):
            matches.append([p,fa,photon[selected[0],1]])
    return np.array(sorted(matches))


def run(cfg):
    points = scaled_points(cfg)
    records = {}
    all_diff = []
    for regime in ["attractive_normal","attractive_ordered","repulsive"]:
        atom,light = (points[k+"_"+regime] for k in ("atom","photon"))
        pairs = match(atom,light)
        verify = match(light,atom)
        np.testing.assert_allclose(pairs,verify[:,[0,2,1]],atol=1e-6,rtol=0)
        pp,fa,fl = pairs.T
        diff = fl-fa
        all_diff.extend(diff)
        worst = np.argmax(abs(diff))
        row = {
            "directly_matched_power_settings":len(pairs),
            "unmatched_atom_photon_counts":[len(atom)-len(pairs),len(light)-len(pairs)],
            "mean_signed_photon_minus_atom_kHz":float(np.mean(diff)),
            "rms_difference_kHz":float(np.sqrt(np.mean(diff**2))),
            "largest_difference_power_atom_photon_kHz":pairs[worst].tolist(),
            "first_and_last_power_atom_photon_kHz":[pairs[0].tolist(),pairs[-1].tolist()]}
        if regime == "attractive_normal":
            row["cross_power_nulls_rms_vs_photon_kHz"] = {}
            for f0 in cfg["baseline_kHz"]:
                prediction = f0*np.sqrt(1-pp)
                row["cross_power_nulls_rms_vs_photon_kHz"][str(f0)] = float(np.sqrt(np.mean((fl-prediction)**2)))
        records[regime] = row
    assert len(all_diff) == 28
    mass = cfg["mass_approx_u"]*cfg["atomic_mass_unit_kg"]
    wavelength = cfg["wavelength_nm"]*1e-9
    vx = cfg["planck_J_s"]/(mass*wavelength)
    axis = cfg["ticks_pdf_units"]
    bars = cfg["ordered_most_discrepant_vertical_bars_in_pdf_points"]
    y_per_kHz = (axis["y_10kHz"]-axis["y0"])/10
    bar_gap = (min(bars["photon_y"])-max(bars["atom_y"]))/y_per_kHz
    return {
        "same_pole_comparisons":records,
        "overall_rms_difference_kHz":float(np.sqrt(np.mean(np.array(all_diff)**2))),
        "all_28_abs_diff_le_half_kHz":int(np.sum(np.abs(all_diff)<=0.5)),
        "gap_between_published_vertical_bars_at_1.135_kHz":bar_gap,
        "bare_four_corner_kinetic_frequency_kHz_using_87u":vx/wavelength/1000,
        "free_corner_displacement_um_per_axis_at_7ms":vx*cfg["release_TOF_ms"]*1000,
        "comment":"Frequencies are estimates of published fit-marker centres, not raw spectra or single-shot data."}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(x,6) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    parser.add_argument("--source-archive",type=Path)
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.source_archive:
        verify_source(args.source_archive,cfg)
    actual = rounded(run(cfg))
    target = HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(actual,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    else:
        assert actual == json.loads(target.read_text(encoding="utf-8"))
    print("3871: 28 matching atom/photon settings; unmatched settings retained")
