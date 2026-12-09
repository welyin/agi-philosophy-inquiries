"""Full-space free-energy windows via variational slopes and a block lower bound."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import check as stats
from check import np,read,HERE

def energies(v,invtemp):
    z=np.exp(-(v-v[0])*invtemp).sum()
    return float(v[0]-np.log(z)/invtemp)

def occupations(s,n,bonds):
    det=np.array(list(combinations(range(s.nx*s.ny),n)))
    occ=np.zeros((len(det),s.nx*s.ny),bool)
    occ[np.arange(len(det))[:,None],det]=True
    x,y=np.array(bonds).T
    return occ,(occ[:,x]&occ[:,y]).sum(axis=1)

def run(nx,ny,n,cfg,orig,pin,knobs):
    s,e,u,bonds=stats.geometry(nx,ny,n,orig,pin)
    m=s.flux
    basis,idx,sign=stats.fermion_map(m,n)
    h,pop,_=stats.projected_system(e,u[:,:m],bonds,n,s.u)
    one=e[:m][basis].sum(axis=1)
    occ,contact=occupations(s,n,bonds)
    cuts=knobs["high_block_thresholds_V"]
    d=len(occ)-len(h)
    temps=cfg["temperatures_K"]
    vk=orig["interaction_over_h_GHz"]*1e9*stats.flux.HK
    eps=knobs["numerical_energy_padding_V"]
    def limits(mat,wd):
        lo,hi=float(min(wd)),float(max(wd))
        small=mat-np.diag(one)
        # M bounds B B^* since W has spectrum in [lo,hi].
        M=(hi+lo)*small-small@small-hi*lo*np.eye(len(h))
        a=np.linalg.eigvalsh(mat)
        out={str(t):[-float("inf"),energies(a,vk/t)+eps] for t in temps}
        for cut in cuts:
            assert e[m]+lo>cut
            b=np.linalg.eigvalsh(mat-M/(e[m]+lo-cut))
            for t in temps:
                beta=vk/t
                low=-np.logaddexp(-beta*energies(b,beta),np.log(d)-beta*cut)/beta-eps
                out[str(t)][0]=max(out[str(t)][0],float(low))
                assert low<=out[str(t)][1]
        return out
    regions={}
    for r in knobs["radii"]:
        mask=s.masks((0,0),[r])[0]
        op=stats.one_body(u[mask,:m].conj().T@u[mask,:m],idx,sign)
        counts=occ[:,mask].sum(axis=1)
        reads={str(t):[] for t in temps}
        for field in (0,1):
            mat=h+field*pop
            wd=contact+field*s.u*occ[:,0]
            base=limits(mat,wd)
            partial={str(t):[0.,float(n)] for t in temps}
            for eta in knobs["probe_fields_over_V"]:
                plus=limits(mat+eta*op,wd+eta*counts)
                minus=limits(mat-eta*op,wd-eta*counts)
                for t in temps:
                    k=str(t)
                    lwr=(plus[k][0]-base[k][1])/eta
                    upr=(base[k][1]-minus[k][0])/eta
                    partial[k][0]=max(partial[k][0],lwr)
                    partial[k][1]=min(partial[k][1],upr)
            for t in temps:
                k=str(t)
                assert partial[k][0]<=partial[k][1]
                reads[k].append(partial[k])
        for t in temps:
            (a,b),(c,f)=reads[str(t)]
            reads[str(t)]={"unpinned":[a,b],"pinned":[c,f],"matched":[a-f,b-c],
                           "flux_reference":[(n+1/3)*mask.mean()-f,(n+1/3)*mask.mean()-c]}
        regions[str(r)]=reads
    return regions

if __name__=="__main__":
    import json
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    knobs=read("field_inputs.json")
    cfg=read(knobs["source"])
    data={}
    for j in knobs["sample_indices"]:
        nx,ny,n=cfg["samples"][j]
        data[f"{nx}x{ny}"]=run(nx,ny,n,cfg,read(cfg["original"]),read(cfg["pin"]),knobs)
        print(f"{nx}x{ny} full-space counting windows",flush=True)
    if args.check:
        assert stats.matches(data,read("field_results.json"))
    else:
        (HERE/"field_results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
