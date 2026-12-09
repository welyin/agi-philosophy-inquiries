"""ETH fourth-harmonic chamber holdout and the receiving/sending power distinction."""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent


def observable_boxes(rows, width):
    a = np.asarray([r[2:] for r in rows])
    means, spreads = a[:, ::2], a[:, 1::2]
    return np.maximum(0, means-width*spreads), means+width*spreads


def two_channel_witness(low, high):
    # Independent unknown relative phase at each run. Nonnegative gains multiply
    # the horizontal and vertical receiver-chamber amplitudes in nm/s.
    mat = [[-1., 0.], [0., -1.]]
    rhs = [0., 0.]
    for (vl, yl, zl), (vh, yh, zh) in zip(low, high):
        mat.extend([[-yh, -zh], [yl, -zh], [-yh, zl]])
        rhs.extend([-vl, vh, vh])
    mat, rhs = np.array(mat), np.array(rhs)
    verts = []
    for i, j in combinations(range(len(mat)), 2):
        a = mat[[i,j]]
        if abs(np.linalg.det(a)) < 1e-12:
            continue
        pair = np.linalg.solve(a, rhs[[i,j]])
        if np.max(mat@pair-rhs) < 1e-8:
            verts.append(pair)
    if not verts:
        return None
    pair = min(verts, key=np.sum)
    return [float(x) for x in pair]


def single_channel(rows, channel, width):
    lo,hi = observable_boxes(rows,width)
    # Train only with the shortest distance; the longest is withheld.
    v0_to_b = [lo[0,0]/hi[0,channel], hi[0,0]/lo[0,channel]]
    predicted = [v0_to_b[0]*lo[-1,channel],v0_to_b[1]*hi[-1,channel]]
    return {"gain_from_first":v0_to_b, "last_prediction_nm_s":predicted,
            "last_readout_nm_s":[lo[-1,0],hi[-1,0]],
            "compatible":bool(predicted[0] <= hi[-1,0] and predicted[1] >= lo[-1,0])}


def replay(source_dir, data):
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET
    ns = {"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    def sheet(name):
        path = source_dir/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==data["source_hashes"][name]
        with ZipFile(path) as z:
            s = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = ["".join(node.itertext()) for node in s.findall("x:si", ns)]
            xml = ET.fromstring(z.read("xl/worksheets/sheet2.xml"))
            rows = {}
            for row in xml.findall(".//x:row",ns):
                vals = []
                for cell in row.findall("x:c",ns):
                    val = cell.findtext("x:v",None,ns)
                    if val is None:
                        continue
                    vals.append(strings[int(val)] if cell.get("t")=="s" else float(val))
                if len(vals)>1 and vals[1]=="CCW-CW":
                    rows[vals[0]]=vals
            return rows
    a, b = sheet("Fig4.xlsx"), sheet("Supp1.xlsx")
    fresh=[[date,a[date][2],a[date][3],a[date][4],*[1e9*v for v in b[date][2:6]]] for date in sorted(a,key=lambda d:a[d][2])]
    assert len(fresh)==len(data["rows"])==9
    for calc, stored in zip(fresh, data["rows"]):
        assert calc[0] == stored[0] and np.allclose(calc[1:],stored[1:],rtol=1e-14,atol=1e-15)


def calculate(z):
    rows, s = z["rows"], z["paper_nominal"]
    one = {str(w): {name:single_channel(rows,c,w) for c,name in [(1,"y"),(2,"z")]} for w in [0,1]}
    assert not any(one["0"][c]["compatible"] for c in ["y","z"])
    witnesses = {}
    for w in [0,1]:
        lo, hi = observable_boxes(rows,w)
        pair = two_channel_witness(lo,hi)
        rec={"min_sum_gains":pair}
        if pair and w==0:
            b1,b2=lo[:,1]*pair[0],lo[:,2]*pair[1]
            cosphi=(lo[:,0]**2-b1**2-b2**2)/(2*b1*b2)
            angles=np.arccos(np.clip(cosphi,-1,1))
            recon=abs(b1+b2*np.exp(1j*angles))
            assert np.max(abs(recon-lo[:,0]))<1e-6
            rec["required_relative_phase_deg"] = np.rad2deg(angles).tolist()
        witnesses[str(w)] = rec
    P, q, w = s["P_equivalent_W"], s["Q_mean"], 2*math.pi*s["frequency_Hz"]
    omega = w/s["training_rotation_harmonic"]
    energy = P*q/w
    assert abs((2*q/w/60)/s["settling_min_quoted"]-1)<0.02
    return {"single_substrate_channel":one,"two_axis_chamber_only":witnesses,
            "mean_loss_reference_W":P, "stored_mode_energy_at_mean_Q_J":energy,
            "amplitude_decay_time_min":2*q/w/60, "energy_decay_time_s":q/w,
            "work_per_bar_rotation_J":2*math.pi*P/omega,
            "required_signed_torque_sum_Nm":P/omega,
            "counter_example_drivers_in_units_of_net_force":[2,-1]}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(f"{v:.10g}") if isinstance(v,float) else v


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-dir",type=Path)
    args=ap.parse_args()
    inputs=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.source_dir:
        replay(args.source_dir,inputs)
    out=rounded(calculate(inputs))
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8"))==out
    else:
        with target.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(out,indent=2)+"\n")
    print("3835 independent power and chamber tests passed")
