"""Finite full-Fock neutral poles compared with independently charged sectors."""
import argparse
import itertools
import json
import os
from math import pi, sin
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

# Units Delta=2 m of the Wilson material, one flavour includes two physical spins.
U=.16


def spin_rep(active,flavours):
    j=active/2
    z=np.arange(active+1)-j
    off=np.sqrt(j*(j+1)-z[:-1]*(z[:-1]+1))
    p=np.diag(off,1)+np.diag(off,-1)
    h=np.diag(z)-(U/(2*flavours))*(p@p)
    return np.linalg.eigh(h),p,z


def spectral_rows(energy,weights,cut=1e-12):
    rows=[]
    for gap,w in zip(energy,weights):
        if gap<1e-10 or w<cut:
            continue
        if rows and abs(gap-rows[-1][0])<1e-9:
            rows[-1][1]+=w
        else:
            rows.append([float(gap),float(w)])
    return rows


def single_cell(flavours):
    (ev,basis),p,z=spin_rep(2*flavours,flavours)
    ground=basis[:,0]
    weights=abs(basis.T@(p@ground))**2/flavours
    gaps=ev-ev[0]
    rows=spectral_rows(gaps,weights)
    fsum=gaps@weights
    assert np.isclose(fsum,-2*(ground**2)@z/flavours,rtol=1e-11)
    odd_ground=spin_rep(2*flavours-1,flavours)[0][0][0]
    dark_ground=spin_rep(2*flavours-2,flavours)[0][0][0]
    return {"bright_energy":rows[0][0],"bright_weight_per_flavour":rows[0][1],
            "inverse_pole_dynamic_coefficient":1/(2*rows[0][0]*rows[0][1]),
            "distant_charge_pair_cost":2*(odd_ground-ev[0]),
            "dark_sector_minimum":dark_ground-ev[0],"all_positive_energy_first_moment":fsum,
            "first_pole_fraction_of_energy_weighted_sum":rows[0][0]*rows[0][1]/fsum,
            "static_susceptibility_per_flavour":2*np.sum(weights[1:]/gaps[1:])}


def orb_move(mask,i,j):
    if not mask&(1<<j):
        return None
    new=mask^(1<<j)
    if new&(1<<i):
        return None
    sign=(-1)**((mask&((1<<j)-1)).bit_count()+(new&((1<<i)-1)).bit_count())
    return new|(1<<i),sign


def full_number_sector(charge_n,t):
    occupations=[sum(1<<a for a in comb) for comb in itertools.combinations(range(8),charge_n)]
    ids={v:i for i,v in enumerate(occupations)}
    size=len(ids)
    local=[np.zeros((size,size)) for _ in range(2)]
    h=np.zeros((size,size))
    for col,mask in enumerate(occupations):
        for site in range(2):
            for spin in range(2):
                v,c=4*site+spin,4*site+2+spin
                h[col,col]+=.5*((mask>>c&1)-(mask>>v&1))
                for i,j in ((v,c),(c,v)):
                    changed=orb_move(mask,i,j)
                    if changed is not None:
                        row,sgn=changed
                        local[site][ids[row],col]+=sgn
        for left in range(4):
            for i,j in ((left,left+4),(left+4,left)):
                changed=orb_move(mask,i,j)
                if changed is not None:
                    row,sgn=changed
                    h[ids[row],col]-=t*sgn
    for p in local:
        h-=U/2*(p@p)
    eig,basis=np.linalg.eigh(h)
    return eig,basis,local,h


def dimer(t):
    ev,basis,local,h=full_number_sector(4,t)
    def charged_parities(n):
        levels=full_number_sector(n,t)[3]
        masks=[sum(1<<a for a in comb) for comb in itertools.combinations(range(8),n)]
        ids={v:i for i,v in enumerate(masks)}
        swap=np.zeros_like(levels)
        for col,mask in enumerate(masks):
            left,right=mask&15,mask>>4
            swap[ids[(left<<4)|right],col]=(-1)**(left.bit_count()*right.bit_count())
        assert np.allclose(swap@levels,levels@swap)
        sign,vec=np.linalg.eigh(swap)
        return {s:float(np.linalg.eigvalsh(vec[:,np.isclose(sign,s)].T@levels@vec[:,np.isclose(sign,s)])[0]) for s in (-1,1)}
    add,remove=charged_parities(5),charged_parities(3)
    sep={s:min(add[i]+remove[i*s] for i in (-1,1))-2*ev[0] for s in (-1,1)}
    gap=min(sep.values())
    ports={}
    for label,sgn in (("in_phase",1),("out_of_phase",-1)):
        p=(local[0]+sgn*local[1])/np.sqrt(2)
        w=abs(basis.T@(p@basis[:,0]))**2
        rows=spectral_rows(ev-ev[0],w)
        first=(ev-ev[0])@w
        commutator=2*p@h@p-p@p@h-h@p@p
        assert np.isclose(first,.5*basis[:,0]@commutator@basis[:,0])
        ports[label]={"first_pole":rows[0],"below_global_charged_threshold":bool(rows[0][0]<gap),
                      "same_parity_charge_threshold":sep[sgn],"below_same_parity_threshold":bool(rows[0][0]<sep[sgn]),
                      "first_moment":first,"all_resolvable_rows":rows}
    return {"t_over_Delta":t,"distant_charge_pair_cost":gap,"ports":ports}


def calculate():
    ref={str(n):single_cell(n) for n in [1,2,4,8,16,32,64]}
    both=[dimer(t) for t in [0.,.04,.08,.16,.24]]
    for port in both[0]["ports"].values():
        np.testing.assert_allclose(port["first_pole"],[ref["1"]["bright_energy"],ref["1"]["bright_weight_per_flavour"]])
    assert np.isclose(both[0]["distant_charge_pair_cost"],ref["1"]["distant_charge_pair_cost"])
    root=np.sqrt(1+U**2)
    np.testing.assert_allclose([ref["1"]["bright_energy"],ref["1"]["bright_weight_per_flavour"],
                               ref["1"]["distant_charge_pair_cost"]],[root-U,2*(1+U/root),2*root+U-1])
    rpa=np.sqrt(1-4*U)
    return {"Delta_in_old_units":4*sin(pi/16),"U_over_Delta":U,"large_N_collapsed_band":{
            "collective_frequency_over_Delta":rpa,"weight_per_flavour":2/rpa,
            "static_susceptibility_times_Delta":4/rpa**2,"inverse_pole_dynamic_coefficient":.25},
            "exact_single_cells":ref,"exact_dimers":both}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(x) for x in value]
    return float(f"{value:.11g}") if isinstance(value,(float,np.floating)) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    out=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
        print("3271 independent check passed")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

