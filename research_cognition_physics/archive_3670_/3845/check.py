"""Reproduce late-density transfer and finite matter/link witness (SI frequencies in Hz)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent


def cells(path):
    with ZipFile(path) as z:
        xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    return {c.get("r"): float(c.findtext("{*}v")) for c in xml.findall(".//{*}c")
            if c.findtext("{*}v") is not None and c.get("t") != "s"}


def numbers(table, cols):
    return [[table[c + str(i)] for c in cols] for i in range(1, 400)
            if all(c + str(i) in table for c in cols)]


def extract(folder):
    names = ("fig3", "fig4d", "figs5")
    tables = {n: cells(folder / (n + ".xlsx")) for n in names}
    digest = {n: hashlib.sha256((folder / (n + ".xlsx")).read_bytes()).hexdigest()
              for n in names}
    blue = numbers(tables["fig4d"], "ABC")
    assert blue == numbers(tables["figs5"], "DEF")
    blue_3 = numbers(tables["fig3"], "ABC")
    assert len(blue) == len(blue_3)
    # The dimensionless-time trace repeats the same observations and SEMs.
    k_per_ms = blue_3[1][0] / blue[1][0]
    for (t, n, s), (kt, n2, s2) in zip(blue, blue_3):
        assert abs(kt - t*k_per_ms) < 1e-10 and (n,s) == (n2,s2)
    energies = numbers(tables["fig4d"], "IJ")
    assert energies == numbers(tables["figs5"], "AB")
    picked = [min(energies, key=lambda x: abs(x[0] - t)) for t in (0, 6.8, 13)]
    return {"xlsx_sha256": digest, "energy_curve_selected": picked, "kappa_per_ms": k_per_ms,
            "strong0_ms": blue, "strong6p8_ms": numbers(tables["fig4d"], "EFG"),
            "strong13_ms": numbers(tables["figs5"], "HIJ"),
            "weak0_scaled_time": numbers(tables["fig3"], "EFG")}


def summary(rows, window, scale):
    arr = np.array([r for r in rows if window[0] <= r[0]*scale <= window[1]])
    return {"points":len(arr), "arithmetic_mean":float(arr[:,1].mean()),
            "sem_if_independent":float(np.linalg.norm(arr[:,2])/len(arr)),
            "sd_upper_unknown_covariance":float(arr[:,2].mean()),
            "range":list(map(float,[min(arr[:,1]),max(arr[:,1])]))}


def witness_check(m):
    # Full matter/link tensor coordinates, but keep only distinct physical
    # matter words and link words, whose tensor product ALSO includes violations.
    L = 4
    links = [s for s in range(2**(L-1)) if not (s & (s<<1))]
    n_words = [((1<<L)-1) ^ (d | (d<<1)) for d in links]
    size = len(links)
    assert len(set(n_words)) == size
    matter_n = np.array([v.bit_count() for v in n_words])
    idx = np.arange(size)*(size+1)
    hop = np.zeros((size,size))
    for i,s in enumerate(links):
        for j,t in enumerate(links):
            if (s^t).bit_count()==1:
                hop[i,j] = .5
    kinetic = np.zeros((size**2,size**2))
    kinetic[np.ix_(idx,idx)] = hop
    def pt(x):
        return x.reshape(size,size,size,size).transpose(0,3,2,1).reshape(size**2,size**2)
    assert np.isclose(np.max(abs(np.linalg.eigvalsh(pt(kinetic)))),.5)
    phases = np.diag([(-1)**d.bit_count() for d in links])
    H = np.diag(m*matter_n) + hop
    assert np.allclose(phases@H@phases-H,-2*hop)
    en,U = np.linalg.eigh(H)
    psi = (U*np.exp(-1j*en*1.3)) @ U[0,:]
    K = (psi.conj() @ hop @ psi).real
    N = abs(psi)**2 @ matter_n
    assert np.isclose(K, m*(L-N))
    rho = np.zeros(kinetic.shape, dtype=complex)
    rho[np.ix_(idx,idx)] = np.outer(psi,psi.conj())
    # Contaminate with a coherent product state carrying nonzero weight outside P.
    v = np.ones(size**2)/size
    rho = .85*rho + .15*np.outer(v,v)
    neg = -np.minimum(np.linalg.eigvalsh(pt(rho)),0).sum()
    p = rho[idx,idx].real.sum()
    lower = abs(np.trace(rho@kinetic).real)-(1-p)/2
    assert neg >= lower - 1e-12 and lower > 0
    return {"small_L":L,"P_weight":p,"full_negativity":neg,"witness_lower":lower}


def calc(cfg):
    d=cfg["measurements"]
    k=d["kappa_per_ms"]
    regs = [(s,scale) for s,scale in [("strong0_ms",k),("strong6p8_ms",k),
                                      ("strong13_ms",k),("weak0_scaled_time",1.)]]
    windows={}
    for lo,hi in cfg["scaled_time_windows"]:
        windows[str(lo)+"-"+str(hi)]={s:summary(d[s],[lo,hi],scale) for s,scale in regs}
    main=next(iter(windows.values()))
    baseline=main["strong0_ms"]
    gaps={}
    for s,_ in regs[1:]:
        g=main[s]
        err=g["sd_upper_unknown_covariance"]+baseline["sd_upper_unknown_covariance"]
        delta=g["arithmetic_mean"]-baseline["arithmetic_mean"]
        gaps[s]={"mean_minus_baseline":delta,"signed_difference_with_unit_error_budget":
                 [delta-err,delta+err],"max_one_sd_using_reported_errors":err}
    r=cfg["roi_minimum_matter_sites"]
    m=cfg["m_over_kappa"]
    deflection=1-baseline["arithmetic_mean"]
    deficit_min=r*max(0,deflection-baseline["sd_upper_unknown_covariance"])
    work=2*abs(m)*deficit_min
    return {"windows":windows,"gaps":gaps,"initial_densities":{s:d[s][0][1] for s,_ in regs},
            "conditional_full_chain":{"roi_sites":r,"central_kinetic_magnitude_lower_kappa":r*abs(m)*deflection,
            "one_quoted_error_negativity_lower":abs(m)*deficit_min,
            "one_quoted_error_kick_work_lower_h_kappa":work,
            "one_quoted_error_kick_work_lower_J_per_chain":work*k*1000*6.62607015e-34},
            "small_active_loop_check":witness_check(m)}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-38)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-dir", type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_dir:
        assert extract(args.source_dir) == cfg["measurements"]
    result=calc(cfg)
    dest=HERE/"results.json"
    if args.check:
        assert close(result,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3845 source traces, late windows, energy and partial-transpose witness checked")
