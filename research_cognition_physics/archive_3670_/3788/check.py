"""Finite-density enlargement of the 3787 pump material; no readout-specific fit."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from itertools import combinations
import math
from pathlib import Path
import sys
import importlib.util
import json
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("flux_sample",HERE/"../3787/check.py")
flux=importlib.util.module_from_spec(spec)
spec.loader.exec_module(flux)

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def fermion_map(orbitals,particles):
    """For each (N-1)-determinant and orbital, produce its signed insertion."""
    states=list(combinations(range(orbitals),particles))
    lookup={s:i for i,s in enumerate(states)}
    parents=list(combinations(range(orbitals),particles-1))
    idx=np.zeros((len(parents),orbitals),int)
    signs=np.zeros_like(idx)
    for row,part in enumerate(parents):
        for i in range(orbitals):
            if i not in part:
                idx[row,i]=lookup[tuple(sorted(part+(i,)))]
                signs[row,i]=(-1)**sum(j<i for j in part)
    return np.array(states),idx,signs

def geometry(nx,ny,particles,cfg,pin):
    s=flux.Sample(3*particles+1,dict(cfg,size=[nx,ny]),pin)
    raw,u=np.linalg.eigh(s.hopping(0,0))
    e=s.filter(raw)
    m=3*particles+1
    assert (raw<s.center).sum()==m
    assert np.all(e>=0) and e[m]>190
    bonds=list(zip(range(nx*ny),s.xnext))+list(zip(range(nx*ny),s.ynext))
    return s,e,u,bonds

def one_body(h,idx,signs):
    size=idx.max()+1
    out=np.zeros((size,size),complex)
    for row,sg in zip(idx,signs):
        mask=sg!=0
        sign=sg[mask]
        out[np.ix_(row[mask],row[mask])]+=sign[:,None]*h[np.ix_(mask,mask)]*sign
    return out

def projected_system(e,orb,bonds,n,amplitude):
    m=orb.shape[1]
    states,idx,signs=fermion_map(m,n)
    levels=e[:m][states].sum(axis=1)
    h=np.diag(levels.astype(complex))
    # Inserting into an (N-2)-orbital parent adds a pair with its fermion sign.
    parents=list(combinations(range(m),n-2))
    lookup={tuple(v):i for i,v in enumerate(states)}
    for p in parents:
        valid=[k for k in range(m) if k not in p]
        pairs=list(combinations(valid,2))
        a,b=np.array(pairs).T
        indices=[lookup[tuple(sorted(p+x))] for x in pairs]
        sg=np.array([(-1)**sum((v<i)+(v<j) for v in p) for i,j in pairs])
        x,y=np.array(bonds).T
        f=(orb[x[:,None],a]*orb[y[:,None],b]-orb[x[:,None],b]*orb[y[:,None],a])*sg
        h[np.ix_(indices,indices)]+=f.conj().T@f
    pin=one_body(amplitude*np.outer(orb[0].conj(),orb[0]),idx,signs)
    def density(rho):
        # D_ij = Tr(rho a_j^dagger a_i); the site matrix is orb D orb^dagger.
        reduced=np.zeros((m,m),complex)
        for row,sg in zip(idx,signs):
            reduced+=rho[np.ix_(row,row)]*sg[:,None]*sg
        return np.einsum('ri,ij,rj->r',orb,reduced,orb.conj()).real
    return h,pin,density

def full_system(e,orb,bonds,n,amplitude):
    sites=len(e)
    states,idx,signs=fermion_map(sites,n)
    occ=np.zeros((len(states),sites),bool)
    occ[np.arange(len(states))[:,None],states]=True
    x,y=np.array(bonds).T
    contact=(occ[:,x]&occ[:,y]).sum(axis=1)
    h=one_body((orb*e)@orb.conj().T,idx,signs)
    h[np.diag_indices(len(h))]+=contact
    return h,np.diag(amplitude*occ[:,0]),lambda rho:rho.diagonal().real@occ

def thermal(system,temps,vinK,full_numeric=False):
    h,pin,density=system
    collected=[]
    for field in (0,1):
        e,u=np.linalg.eigh(h+field*pin)
        rows={}
        for temp in temps:
            beta=vinK/temp
            w=np.exp(-(e-e[0])*beta)
            logz=float(np.log(w.sum())-beta*e[0])
            w/=w.sum()
            if full_numeric:
                profile=density(np.diag((abs(u)**2)@w))
            else:
                profile=density((u*w)@u.conj().T)
            rows[str(temp)]=(profile,logz)
        collected.append(rows)
    return collected

def norm_upper(s,n,amplitude):
    nsite=s.nx*s.ny
    adj={k:{s.xnext[k],s.ynext[k]} for k in range(nsite)}
    peak=[0.,0.]
    for cell in combinations(range(nsite),n):
        contact=sum(len(adj[k].intersection(cell)) for k in cell)
        peak[0]=max(peak[0],contact)
        peak[1]=max(peak[1],contact+amplitude*(0 in cell))
    return peak

def summarize(temps,pair,s,n,radii):
    sites=s.nx*s.ny
    masks=s.masks((0,0),radii)
    rows={}
    for t in temps:
        un,pin=[v[str(t)][0] for v in pair]
        assert max(abs(sum(x)-n) for x in (un,pin))<2e-9
        rows[str(t)]=[dict(radius=r,sites=int(mask.sum()),
                        unpinned=float(un[mask].sum()),pinned=float(pin[mask].sum()),
                        matched=float((un-pin)[mask].sum()),
                        fixed_density=float(n*mask.mean()-pin[mask].sum()),
                        flux_reference=float((n+1/3)*mask.mean()-pin[mask].sum()))
                       for r,mask in zip(radii,masks)]
    return rows

def trial(nx,ny,n,cfg,orig,pin):
    s,e,u,bonds=geometry(nx,ny,n,orig,pin)
    m=3*n+1
    temps=cfg["temperatures_K"]
    vk=orig["interaction_over_h_GHz"]*1e9*flux.HK
    low=projected_system(e,u[:,:m],bonds,n,s.u)
    eff=thermal(low,temps,vk)
    rows=summarize(temps,eff,s,n,cfg["radii"])
    out={"low_orbitals":m,"full_dimension":math.comb(len(e),n),"low_dimension":len(low[0]),
         "band_edges_V":e[m-1:m+1].tolist(),"projected":rows}
    qdim=out["full_dimension"]-out["low_dimension"]
    bound={}
    peak=norm_upper(s,n,s.u)
    for t in temps:
        ds=[]
        for field,w in enumerate(peak):
            # PSD interaction W has off-block norm no greater than half its range.
            base=eff[field][str(t)][1]
            beta=vk/t
            choices=[]
            for threshold in np.linspace(e[m]/100,e[m]*0.99,99):
                shift=(w/2)**2/(e[m]-threshold)
                logratio=np.logaddexp(beta*shift,np.log(qdim)-beta*threshold-base)
                choices.append(float(logratio))
            ds.append(min(1.,math.sqrt(max(0.,min(choices))/2)))
        bound[str(t)]={"trace_distance_upper_unpinned_pinned":ds,
                       "matched_number_error_upper_e":n*sum(ds)}
    out["full_vs_projected_bound"]=bound
    if nx*ny<=cfg["full_basis_max_sites"]:
        full=thermal(full_system(e,u,bonds,n,s.u),temps,vk,True)
        fs=summarize(temps,full,s,n,cfg["radii"])
        out["full"]=fs
        out["measured_projection_errors_by_T"]={str(t):max(abs(q["matched"]-p["matched"]) for q,p in zip(fs[str(t)],rows[str(t)])) for t in temps}
    return out

def matches(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=5e-8)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    cfg=read("inputs.json")
    old=read(cfg["original"])
    pin=read(cfg["pin"])
    out={}
    for nx,ny,n in cfg["samples"]:
        tag=f"{nx}x{ny}"
        out[tag]=trial(nx,ny,n,cfg,old,pin)
        print(tag,flush=True)
    if args.check:
        assert matches(out,read("results.json"))
        print("3788 scaled samples, profiles and full-space projection limits verified")
    else:
        (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
