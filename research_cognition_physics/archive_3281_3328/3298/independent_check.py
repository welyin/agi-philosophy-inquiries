"""Compact transverse integer-flux sector and an explicit Gauss-compatible charge shuttle."""
import argparse
from itertools import product
import json
from math import cos, isclose, pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def transverse(cfg,bound):
    length,ny,nz=cfg["periods_xyz"]
    assert ny==nz==1
    sector=[]
    for first in product(range(-bound,bound+1),repeat=length-1):
        last=-sum(first)
        if abs(last)>bound:
            continue
        state=(*first,last)
        if sum(i*v for i,v in enumerate(state))%length==0:
            sector.append(state)
    index={s:k for k,s in enumerate(sector)}
    fields=np.asarray(sector)
    rows=np.arange(len(sector))
    h=np.diag(cfg["electric_U"]*np.sum(fields**2,axis=1)/2)
    links=[]
    for r in range(length):
        hop=np.zeros(length,dtype=int)
        hop[r],hop[(r-1)%length],hop[(r-2)%length]=1,-2,1
        ends=np.array([index.get(tuple(s),-1) for s in fields+hop])
        i,j=rows[ends>=0],ends[ends>=0]
        h[i,j]-=cfg["exchange_K"]/2
        h[j,i]-=cfg["exchange_K"]/2
        links.append((i,j))
    e,u=np.linalg.eigh(h)
    g=u[:,0]
    cos_exchange=sum(g[i]@g[j] for i,j in links)/length
    gaps=e[1:]-e[0]
    records={}
    for m in cfg["transverse_probe_momenta_in_fourier_units"]:
        k=2*pi*m/length
        source=sqrt(2/length)*fields@np.cos(k*np.arange(length))
        strengths=2*(u[:,1:].T@(source*g))**2
        sumrule=float(gaps@strengths)
        predicted=cfg["exchange_K"]*(2*sin(k/2))**4*cos_exchange
        assert isclose(sumrule,predicted,rel_tol=2e-11)
        low,high=cfg["spectral_readout_band"]
        select=(gaps>=low)&(gaps<=high)
        records[str(m)]={
            "energy_weighted_sum":sumrule,
            "fraction_of_energy_weight_in_band":float((gaps[select]@strengths[select])/sumrule),
            "impulse_to_electric_response":{str(t):float(np.sin(t*gaps)@strengths)
                                             for t in cfg["impulse_holdout_times"]}}
    return {"sector_dimension":len(sector),"ground_energy":float(e[0]),"sector_gap":float(gaps[0]),
            "cosine_exchange_expectation":float(cos_exchange),"momenta":records}


def dipole(cfg):
    length=cfg["matter_dipole_x_period"]
    # An open z slice containing both charges, with periodic transverse x.
    field=np.zeros((length,length,4),int)
    field[np.arange(length),np.arange(length),2]=1
    charge=np.roll(field,-1,axis=2)-field
    for x in range(length):
        nxt=(x+1)%length
        step=np.zeros((length,4),int)
        step[x,2],step[nxt,2]=-1,1
        assert np.array_equal(field[x]+step,field[nxt])
        assert np.array_equal(np.roll(step,-1,axis=1)-step,charge[nxt]-charge[x])
        assert np.count_nonzero(charge[x])==2
    t=cfg["matter_dipole_hopping"]
    move=np.roll(np.eye(length),1,axis=0)
    h=-t*(move+move.T)
    q=2*pi*np.arange(length)/length
    assert np.allclose(np.linalg.eigvalsh(h),np.sort(-2*t*np.cos(q)))
    return {"transverse_translation_bandwidth":4*t,"max_packet_group_speed":2*t,
            "energy_of_flux_record_all_positions":cfg["electric_U"]/2}


def calc():
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    small,large=[transverse(cfg,b) for b in cfg["electric_cutoffs"]]
    for key in ("ground_energy","sector_gap","cosine_exchange_expectation"):
        assert abs(small[key]-large[key])<1e-5
    for m,row in large["momenta"].items():
        other=small["momenta"][m]
        assert abs(other["energy_weighted_sum"]-row["energy_weighted_sum"])<3e-6
        assert abs(other["fraction_of_energy_weight_in_band"]-row["fraction_of_energy_weight_in_band"])<3e-4
    last=large["momenta"]
    return {"small_basis_dimension":small["sector_dimension"],"large_basis":large,
            "sum_ratio_second_to_first":last["2"]["energy_weighted_sum"]/last["1"]["energy_weighted_sum"],
            "rigorous_gap_lower_bound_in_this_sector":2*cfg["electric_U"]-5*cfg["exchange_K"],
            "dipole_readout":dipole(cfg)}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    return isclose(a,b,rel_tol=1e-8,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    if args.check:
        assert close(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf-8")))
        print("3298 compact integer tensor exchange, finite-band electric sum and charge shuttle verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
