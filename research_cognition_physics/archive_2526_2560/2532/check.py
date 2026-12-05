"""Exact uniform-type counts, reversible transition test, entropy and return readout."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent


def falls(c, k):
    return math.prod(range(c-k+1,c+1))


def choose(n,k):
    return math.comb(n,k) if 0<=k<=n else 0


def moment_table(counts, ends):
    # Entries are E[binom(I,j) binom(F,k)] on a common exact denominator.
    m=sum(counts[0])
    jmax=min(row[1] for row in counts)
    kmax=min(row[f] for row,f in zip(counts,ends))
    top=jmax+kmax
    assert top<=m
    denom=falls(m,top)**3*math.factorial(top)
    out={}
    for j in range(jmax+1):
        for k in range(kmax+1):
            num=math.prod(falls(row[1],j)*falls(row[f],k) for row,f in zip(counts,ends))
            den=falls(m,j+k)**3*math.factorial(j)*math.factorial(k)
            assert denom % den==0
            out[j,k]=num*(denom//den)
    return out,denom,top,jmax,kmax


def signed_prob(table,t):
    moments,den,top,jmax,kmax=table
    total=0
    for (j,k),weight in moments.items():
        n=j+k
        idx=t+k
        if 0<=idx<=n:
            sign=-1 if (n-t)%2 else 1
            total+=sign*choose(n,idx)*weight*(2**(top-n))
    return Q(total,den*2**top)


def joint_counts(table):
    moments,den,_,jmax,kmax=table
    law={}
    for a in range(jmax+1):
        for b in range(kmax+1):
            num=sum((-1 if (j-a+k-b)%2 else 1)*choose(j,a)*choose(k,b)*weight
                    for (j,k),weight in moments.items() if j>=a and k>=b)
            assert num>=0
            if num:
                law[a,b]=Q(num,den)
    assert sum(law.values())==1
    return law


def sector_ratio(counts,ends,t):
    # relative number of four-track microstates
    ratio=Q(1)
    nxt=[]
    for row, f in zip(counts,ends):
        moved=row.copy()
        moved[1]-=t
        moved[f]+=t
        assert min(moved)>=0
        ratio*=Q(math.prod(map(math.factorial,row)),math.prod(map(math.factorial,moved)))
        nxt.append(moved)
    return ratio,nxt


def shannon(weights):
    return -math.fsum(p*math.log(p) for p in weights if p>0)


def coarse_loss_and_return(L,F):
    # In each fixed dark configuration initially only the weight-F subspace is populated.
    if not L:
        return 0.,1.
    eigs=[]
    dim=choose(L,F)
    for w in range(L+1):
        p=choose(L,w)/2**L
        if F==0 or L==1:
            eigs.append(p)
        else:
            assert F==1
            eigs.append(p*(L-2*w)**2/L)
            eigs.extend([p*4*w*(L-w)/(L*(L-1))]*(L-1))
    assert abs(sum(eigs)-dim)<1e-12
    entropy_change=shannon(v/dim for v in eigs)-math.log(dim)
    return entropy_change, sum(v*v for v in eigs)/dim


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    counts=json.loads((HERE/cfg["inventory"]).read_bytes())["counts_012"]
    contact=json.loads((HERE/cfg["contact"]).read_bytes())
    ends=contact["flipped"]
    assert contact["initial"]==[1]*4 and ends==[0,2,2,0]
    table=moment_table(counts,ends)
    law=joint_counts(table)
    p={t:signed_prob(table,t) for t in range(-table[-1],table[-2]+1)}
    assert all(v>0 for v in p.values()) and sum(p.values())==1
    for t,prob in p.items():
        independently=sum(amount*Q(choose(a+b,t+b),2**(a+b))
                          for (a,b),amount in law.items())
        assert prob==independently
    m=sum(counts[0])
    local=math.prod(Q(row[1],row[f]) for row,f in zip(counts,ends))
    mean=math.fsum(t*float(v) for t,v in p.items())
    assert float(m*(math.prod(Q(row[1],m) for row in counts)
                    -math.prod(Q(row[f],m) for row,f in zip(counts,ends)))/2)==float(sum(t*v for t,v in p.items()))
    volume_term=math.fsum(float(v)*math.log(float(sector_ratio(counts,ends,t)[0])) for t,v in p.items())
    sh=shannon(float(v) for v in p.values())
    coarse_gain=sh+volume_term
    coherence=0.; echo=0.
    for (a,b),amount in law.items():
        loss,success=coarse_loss_and_return(a+b,b)
        coherence+=float(amount)*loss
        echo+=float(amount)*success
    weighted_reverse=sum(v*v/sector_ratio(counts,ends,t)[0] for t,v in p.items())
    assert 0<coherence<coarse_gain and weighted_reverse<1 and echo<1
    contracted=[]
    for t in cfg["audit_reverse_T"]:
        ratio,nxt=sector_ratio(counts,ends,t)
        back=signed_prob(moment_table(nxt,ends),-t)
        assert p[t]==ratio*back
        contracted.append(dict(T=t,forward=float(p[t]),fresh_reverse=float(back),
                               ratio_exact=str(ratio),ratio=float(ratio)))
    def roundf(v):
        if isinstance(v,dict):
            return {k:roundf(x) for k,x in v.items()}
        if isinstance(v,list):
            return [roundf(x) for x in v]
        if isinstance(v,float):
            return float(f"{v:.12g}")
        return v
    return roundf(dict(range_T=[min(p),max(p)],source_stationary=False,
          heat_scale_single_track_gibbs_ratio=float(local),per_batch_mean_T=mean,
          forward_return_records=contracted,entropy_in_nats=dict(
          Shannon_T=sh,mean_log_sector_volume_ratio=volume_term,
          fresh_equilibrated_mixture_minus_original=coarse_gain,
          added_by_true_unread_T_record=coherence,within_sector_remaining=coarse_gain-coherence,
          Gibbs_unlimited_heat_affinity_times_mean_T=math.log(float(local))*mean),
          inverse_no_record_return=1.,inverse_after_true_T_record_return=echo,
          reverse_mixed_return_initial_sector=float(weighted_reverse),
          full_forward_sorted=[{"T":t,"p":float(v)} for t,v in p.items()]))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    audit=ap.parse_args().check
    payload=json.dumps(run(),sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if audit:
        assert json.loads(path.read_bytes())==json.loads(payload)
    else:
        path.write_bytes(payload.encode())
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
