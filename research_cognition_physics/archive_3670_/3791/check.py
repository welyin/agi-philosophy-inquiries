"""Bound the full Gibbs profiles through the actual virtual transitions of one and two fermions."""
import argparse
import importlib.util
import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("enlarge",HERE/"../3788/check.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

def read(p):
    return json.loads((HERE/p).read_text(encoding="utf8"))

def basis(m,n):
    v=list(combinations(range(m),n))
    return v,{s:i for i,s in enumerate(v)}

def sign(p,i):
    return (-1)**sum(v<i for v in p)

class Couplings:
    def __init__(self,u,bonds,m,n):
        z=list(range(u.shape[0]))
        h=z[m:]
        ps,lookup=basis(m,n)
        parents,low3=basis(m,n-1)
        d=len(ps)
        self.u,self.m,self.n=u,m,n
        self.parents=parents
        self.lookup=lookup
        self.q1=np.zeros((len(parents),len(h),d),complex)
        self.g2=np.zeros((d,d),complex)
        all_pairs=np.array(list(combinations(z,2)))
        tab={tuple(s):i for i,s in enumerate(all_pairs)}
        left,right=np.array(bonds).T
        i,j=all_pairs.T
        w=u[left[:,None],i]*u[right[:,None],j]-u[left[:,None],j]*u[right[:,None],i]
        q2rows=[tab[ix] for ix in combinations(h,2)]
        for p in combinations(range(m),n-2):
            low=[k for k in range(m) if k not in p]
            pairs=list(combinations(low,2))
            idx=[lookup[tuple(sorted(p+v))] for v in pairs]
            signs=np.array([sign(p,a)*sign(p,b) for a,b in pairs])
            initial=w[:,[tab[v] for v in pairs]]*signs
            pair_block=w[:,q2rows].conj().T@initial
            self.g2[np.ix_(idx,idx)]+=pair_block.conj().T@pair_block
            for k in low:
                row=low3[tuple(sorted(p+(k,)))]
                final=w[:,[tab[k,a] for a in h]]
                block=self.q1[row]
                block[:,idx]+=sign(p,k)*((-1)**len(p))*(final.conj().T@initial)

    def one(self,op):
        """Q1 O P maps for a one-body site potential supplied in orbital basis."""
        m=self.m
        data=[]
        for p in self.parents:
            low=[k for k in range(m) if k not in p]
            idx=[self.lookup[tuple(sorted(p+(k,)))] for k in low]
            sg=np.array([sign(p,k)*(-1)**len(p) for k in low])
            data.append((idx,op[m:,low]*sg))
        return data

    def add_one(self,rows):
        out=self.q1.copy()
        for block,(idx,val) in zip(out,rows):
            block[:,idx]+=val
        return out

    @staticmethod
    def gram_coeffs(core,rows):
        flat=core.reshape(-1,core.shape[-1])
        g00=flat.conj().T@flat
        mix=np.zeros_like(g00)
        g11=np.zeros_like(g00)
        for block,(idx,v) in zip(core,rows):
            mix[:,idx]+=block.conj().T@v
            g11[np.ix_(idx,idx)]+=v.conj().T@v
        return g00,mix+mix.conj().T,g11

def free_energy(v,beta):
    return float(v[0]-math.log(np.exp(-beta*(v-v[0])).sum())/beta)

def full_bracket(A,G1,G2,e,m,n,lo,hi,cut,dim,beta,eps):
    # In Q_j the free one-body energy lies between j*e[m] and j*e[-1]+(n-j)*e[m-1].
    # The interacting Q block need not preserve j; only bound its resolvent by these diagonal operators.
    assert np.min(e)>=0 and np.min(np.diff(e))>=-1e-13
    assert e[m]+lo>cut
    left=A-G1/(e[m]+lo-cut)-G2/(2*e[m]+lo-cut)
    right=A-G1/(e[-1]+(n-1)*e[m-1]+hi-lo)-G2/(2*e[-1]+(n-2)*e[m-1]+hi-lo)
    lower=np.linalg.eigvalsh(left)
    upper=np.linalg.eigvalsh(right)
    inside=upper[upper<cut]
    assert len(inside)>0
    low=-np.logaddexp(-beta*free_energy(lower,beta),np.log(dim)-beta*cut)/beta-eps
    up=free_energy(inside,beta)+eps
    assert low<=up
    return [float(low),float(up)]

def audit_two(cfg,pin):
    s,e,u,bonds=old.geometry(6,3,2,cfg,pin)
    m=s.flux
    cp=Couplings(u,bonds,m,2)
    mask=s.masks((0,0),[2])[0]
    site=np.array(mask,dtype=float)*(-0.016)
    site[0]+=s.u
    op=(u.conj().T*site)@u
    blocks=cp.add_one(cp.one(op))
    gram=blocks.reshape(-1,blocks.shape[-1])
    f,_,_=old.full_system(e,u,bonds,2,s.u)
    i,j=np.array(list(combinations(range(len(e)),2))).T
    k,l=i,j
    V=u[i[:,None],k]*u[j[:,None],l]-u[i[:,None],l]*u[j[:,None],k]
    x=V.conj().T@(f+np.diag(site[i]+site[j]))@V
    groups=(k>=m).astype(int)+(l>=m)
    bb=[x[np.ix_(groups==z,groups==0)] for z in (1,2)]
    err=max(np.max(abs(a.conj().T@a-b)) for a,b in zip(bb,[gram.conj().T@gram,cp.g2]))
    assert err<5e-11
    return float(err)

def compute(settings):
    cfg=read(settings["source"])
    orig=read("../3782/inputs.json")
    pin=read("../3786/inputs.json")
    nx,ny,n=settings["shape"]
    s,e,u,bonds=old.geometry(nx,ny,n,orig,pin)
    m=s.flux
    h,pot,_=old.projected_system(e,u[:,:m],bonds,n,s.u)
    _,idx,sg=old.fermion_map(m,n)
    cp=Couplings(u,bonds,m,n)
    pin_one=cp.one(s.u*np.outer(u[0].conj(),u[0]))
    core=[cp.q1,cp.add_one(pin_one)]
    beta=orig["interaction_over_h_GHz"]*1e9*old.flux.HK/settings["temperature_K"]
    dim=math.comb(nx*ny,n)
    out={}
    for rad in settings["radii"]:
        mask=s.masks((0,0),[rad])[0]
        op=u[mask].conj().T@u[mask]
        lowop=old.one_body(op[:m,:m],idx,sg)
        qop=cp.one(op)
        counts=[]
        all_energy=[]
        for field in (0,1):
            g0,g_mix,g11=cp.gram_coeffs(core[field],qop)
            energies={}
            eta_list=settings["count_slopes_over_V"]
            for eta in [0.]+eta_list+[-x for x in eta_list]:
                A=h+field*pot+eta*lowop
                gram=g0+eta*g_mix+eta**2*g11
                low=min(0.,n*eta)
                high=2*n+field*s.u+max(0.,n*eta)
                energies[str(eta)]=full_bracket(A,gram,cp.g2,e,m,n,low,high,settings["low_energy_limit_V"],dim,beta,settings["padding_free_energy_V"])
            base=energies[str(0.)][1]
            down=max((energies[str(x)][0]-base)/x for x in eta_list)
            up=min((base-energies[str(-x)][0])/x for x in eta_list)
            assert down<=up
            counts.append([down,up])
            all_energy.append(energies)
        (a,b),(c,d)=counts
        out[str(rad)]={"full_F_intervals_V":all_energy,"full_unpinned":counts[0],"full_pinned":counts[1],
                       "full_matched":[a-d,b-c],"flux_reference":[(n+1/3)*mask.mean()-d,(n+1/3)*mask.mean()-c]}
    err=audit_two(orig,pin)
    return {"direct_full_basis_coupling_audit_max_error":err,"cold_square":out}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=compute(read("inputs.json"))
    if args.check:
        assert old.matches(out,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    for r,v in out["cold_square"].items():
        print(r,v["full_matched"],v["flux_reference"])
