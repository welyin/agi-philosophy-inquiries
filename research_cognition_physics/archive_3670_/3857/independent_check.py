"""Reconstruct open-chain charge windows and multi-pair statistics from source tables."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

def read_numeric_rows(path, sheet):
    """Read numeric records by sheet name; preserve column positions and skip text headings."""
    with ZipFile(path) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//x:sheet",NS)
        rid = next(s.attrib[REL] for s in sheets if s.attrib["name"] == sheet)
        links = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(s.attrib["Target"] for s in links if s.attrib["Id"] == rid)
        path_in_book = target.lstrip("/") if target.startswith("/") else "xl/"+target
        records = []
        for r in ET.fromstring(book.read(path_in_book)).findall(".//x:row",NS):
            row = {}
            for c in r.findall("x:c",NS):
                v = c.find("x:v",NS)
                if v is not None and c.attrib.get("t","n") == "n":
                    col = "".join(x for x in c.attrib["r"] if x.isalpha())
                    row[col] = float(v.text)
            if "A" in row:
                records.append(row)
        return records

def replay(source, frozen):
    for f,digest in frozen["source_sha256"].items():
        assert sha256((source/f).read_bytes()).hexdigest()==digest, f
    def rows(fig,part):
        return read_numeric_rows(source/f"data_Figure_{fig}.xlsx",f"Figure_{fig}_{part}")
    def series(row,n):
        return [row[chr(ord("C")+i)] for i in range(n)]
    neg = []
    for n,g,e,m in zip(rows(4,"b"),rows(4,"c"),rows(4,"d"),rows(4,"e"),strict=True):
        assert n["A"] == g["A"] == e["A"] == m["A"]
        neg.append([n["A"],series(n,10),series(g,9),e["B"],m["B"]])
    pos = []
    for n,g,m in zip(rows(2,"a"),rows(2,"b"),rows(3,"b"),strict=True):
        assert n["A"] == g["A"] == m["A"]
        tot = sum((9-i)*(x-1) for i,x in enumerate(series(n,10)))
        pos.append([n["A"],tot,g["C"],m["B"],m["C"]])
    for actual, expected in zip(neg,frozen["negative"],strict=True):
        for a,b in zip(actual,expected,strict=True):
            np.testing.assert_allclose(a,b,atol=1e-13,rtol=0)
    np.testing.assert_allclose(pos,frozen["positive"],atol=1e-13,rtol=0)

def feasible_mixture(A,y):
    """Nonnegative least squares with active columns; only accept an exact feasible witness."""
    weights = np.zeros(A.shape[1])
    support = np.zeros(A.shape[1],dtype=bool)
    for _ in range(4*A.shape[1]):
        residual = y-A@weights
        if np.max(np.abs(residual)) < 1e-10:
            return weights
        grad = A.T@residual
        grad[support] = -np.inf
        k = int(np.argmax(grad))
        assert grad[k]>1e-12, "No feasible moment reconstruction"
        support[k]=True
        while np.any(support):
            trial = np.zeros_like(weights)
            trial[support] = np.linalg.lstsq(A[:,support],y,rcond=None)[0]
            if np.all(trial[support]>0):
                weights = trial
                break
            bad = support & (trial<=0)
            ratios = weights[bad]/np.maximum(weights[bad]-trial[bad],1e-30)
            weights += min(ratios)*(trial-weights)
            support[weights<1e-12] = False
            weights[~support] = 0
    raise ValueError("Failed to construct a nonnegative witness")

def calculate(inp):
    tol = inp["tolerance_for_numeric_replay"]
    links = np.array([x for x in product((0,1),repeat=9)
                     if not any(a*b for a,b in zip(x,x[1:]))])
    padded = np.pad(links,((0,0),(1,1)))
    holes = padded[:,1:] + padded[:,:-1]
    visible = holes[:,1:]
    G = np.stack([np.mean(visible[:,:9-r]*visible[:,r:],axis=1) for r in range(9)])
    A = np.vstack([np.ones(len(links)),links.T,G])
    D = links.sum(axis=1)
    discrepancies = []
    exact = []
    unconditional_support_bounds = []
    for i,(time,occ,g,e,m) in enumerate(inp["negative"]):
        x = np.cumsum(np.array(occ)-1)[:-1]
        discrepancies.append([x.sum()-e, e-x[0]/2-m, 9*g[0]/2-m])
        pairs_of_holes = np.dot(np.arange(8,0,-1),g[1:])
        # Nonnegative lower bound even when the zero bins are not exact.
        bound = max(0.,(2*pairs_of_holes-9*g[0])/63)
        unconditional_support_bounds.append(round(bound,8))
        moments = np.r_[1,x,g]
        keep = np.all(A[np.abs(moments)<tol] < tol,axis=0)
        if np.all(links[keep,0]==0) and np.max(D[keep]) <= 2:
            # With H=2D, (C(H,2)-D)/4 detects precisely two pairs for D=0,1,2.
            p2 = (pairs_of_holes-e)/4
            w = feasible_mixture(A[:,keep],moments)
            assert abs(np.sum(w[D[keep]==2])-p2)<tol
            exact.append([i,time,round(p2,8)])
    assert np.max(np.abs(discrepancies))<tol
    deviations = []
    for i,(time,xsum,g,m,sem) in enumerate(inp["positive"]):
        assert abs(5*g-m)<tol
        diff = m-(5-xsum)
        if abs(diff)>tol:
            deviations.append([i//13,time,round(diff,8),round(sem,8)])
    assert len(deviations)==2
    return {"allowed_link_patterns":len(links),"negative_times_checked":len(discrepancies),
            "negative_density_to_flux_and_left_window_to_mass_max_residual_below":tol,
            "positive_mass_exact_charge_identity_rows":len(inp["positive"])-len(deviations),
            "positive_mass_other_rows_background_index_time_residual_and_M_SEM":deviations,
            "negative_selected_rows_identified_two_or_more_pairs_index_time_weight":exact,
            "negative_accepted_ensemble_multi_pair_means_lower_bounds_without_zero_support_assumption":unconditional_support_bounds}

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-dir",type=Path)
    opt = parser.parse_args()
    inp=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if opt.source_dir:
        replay(opt.source_dir,inp)
    result=calculate(inp)
    output=HERE/"independent_results.json"
    if opt.check:
        assert json.loads(output.read_text(encoding="utf8")) == result
        print("3857 independent charge windows and multi-pair measures match")
    else:
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
