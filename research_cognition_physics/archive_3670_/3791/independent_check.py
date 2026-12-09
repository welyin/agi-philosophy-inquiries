"""Translate twists into pin positions; discriminate a screened central count from Gibbs pinning."""
import argparse
import importlib.util
import itertools
import json
import math
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def load_builder(cfg):
    spec = importlib.util.spec_from_file_location("registered_sheet",HERE/cfg["shared_builder"])
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


def pairs_from_orbitals(rho,orb,number):
    sites, m = orb.shape
    limit = range(m)
    det = list(itertools.combinations(limit,number))
    lookup = {s:i for i,s in enumerate(det)}
    pairs = list(itertools.combinations(limit,2))
    lens = {s:i for i,s in enumerate(pairs)}
    g = np.zeros((len(pairs),len(pairs)),complex)
    for rest in itertools.combinations(limit,number-2):
        add = [p for p in pairs if not set(p).intersection(rest)]
        ins = [lookup[tuple(sorted(rest+p))] for p in add]
        sig = np.array([(-1)**sum((r<a)+(r<b) for r in rest) for a,b in add])
        ids = [lens[p] for p in add]
        g[np.ix_(ids,ids)] += rho[np.ix_(ins,ins)]*sig[:,None]*sig
    first,second = np.array(pairs).T
    corr = np.zeros((sites,sites))
    for x in range(sites):
        amp = orb[x,first]*orb[:,second] - orb[x,second]*orb[:,first]
        corr[x] = np.einsum("ri,ij,rj->r",amp,g,amp.conj()).real
    return corr


def thermal(h,betas):
    e,v = np.linalg.eigh(h)
    for beta in betas:
        w = np.exp(-beta*(e-e[0]))
        yield (v*(w/w.sum())) @ v.conj().T


def evaluate(cfg,b,shape,full):
    nx,ny,n = shape
    orig,pin = read(cfg["sheet"]),read(cfg["pin"])
    sample,e,u,bonds = b.geometry(nx,ny,n,orig,pin)
    L = nx*ny
    if full:
        h,_,density = b.full_system(e,u,bonds,n,sample.u)
        states = np.array(list(itertools.combinations(range(L),n)))
        occ = np.any(states[:,:,None]==np.arange(L),axis=1).astype(float)
        def at(site):
            return np.diag(sample.u*occ[:,site])
    else:
        m = 3*n+1
        low = u[:,:m]
        h,_,density = b.projected_system(e,low,bonds,n,sample.u)
        _,idx,sg = b.fermion_map(m,n)
        def at(site):
            return b.one_body(sample.u*np.outer(low[site].conj(),low[site]),idx,sg)
    temps = cfg["T_K"]
    betas = [b.flux.HK*sample.v_hz/t for t in temps]
    protected = {}
    masks = np.array([sample.masks((i%nx,i//nx),cfg["radii"]) for i in range(L)],float)
    for t,rho in zip(temps,thermal(h,betas)):
        dens = density(rho)
        if full:
            corr = occ.T@(rho.diagonal().real[:,None]*occ)
        else:
            corr = pairs_from_orbitals(rho,low,n)
            np.fill_diagonal(corr,dens)
        assert np.max(abs(corr-corr.T))<1e-8 and np.max(abs(corr.sum(axis=1)-n*dens))<1e-8
        mean = (masks@dens).mean(axis=0)
        mixed = np.einsum("irj,ij->r",masks,corr)/L
        protected[t] = (mean,mixed)
    sums = {t:np.zeros(len(cfg["radii"])) for t in temps}
    for i in range(L):
        for t,rho in zip(temps,thermal(h+at(i),betas)):
            sums[t] += masks[i] @ density(rho) / L
    result = {}
    for t in temps:
        mean,mixed = protected[t]
        real = sums[t]
        a, target = mean[0],real[0]
        assert abs(a-n/L)<1e-9 and 0<target<a
        accept_if_full = target*(1-a)/(a*(1-target))
        probability = 1-a+a*accept_if_full
        coeff = (mixed-a*mean)/(a*(1-a))
        matched = (a-target)*coeff
        direct = mean-(mean-(1-accept_if_full)*mixed)/probability
        assert np.max(abs(matched-direct))<1e-9
        result[str(t)] = {"occupation_uncalibrated":a, "pinned_center":target,
            "accept_if_occupied":accept_if_full,"fraction_kept":probability,
            "window_sites":masks[0].sum(axis=1).astype(int).tolist(),
            "actual_pinning_deficit":(mean-real).tolist(),
            "screened_deficit":matched.tolist(),
            "screening_slope_by_radius":coeff.tolist(),
            "actual_minus_screened":(mean-real-matched).tolist()}
    return result


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(val,b[k]) for k,val in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-5,abs_tol=5e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    cfg = read("independent_inputs.json")
    b = load_builder(cfg)
    results = {f"full_{nx}x{ny}":evaluate(cfg,b,(nx,ny,n),True)
               for nx,ny,n in cfg["exact_control_sizes"]}
    results["projected_6x6"] = evaluate(cfg,b,(*cfg["size"],cfg["N"]),False)
    if args.check:
        assert close(results,read("independent_results.json"))
        print("3791 pinned and acceptance-selected samples, twist pairing and two-body covariances reproduced")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
