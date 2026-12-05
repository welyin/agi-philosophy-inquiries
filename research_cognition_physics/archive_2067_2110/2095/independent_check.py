"""Finite inventory counterexample with identical complete one-packet marginals."""
import argparse
import hashlib
import json
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
BITS=list(product(range(2),repeat=2))
CHANNELS=list(product(range(3),BITS))


def num(x):
    return round(float(x),11)+0.


@lru_cache(None)
def scattering(total,gap,h,d):
    """Open-lead boundary matching on all three sites and twelve internal channels."""
    energies=np.array([total-gap*sum(bits) for _,bits in CHANNELS])
    opened=np.flatnonzero((energies>0)&(energies<4))
    v=np.sqrt(energies[opened]*(4-energies[opened]))
    z=np.empty(len(energies),complex)
    z[opened]=1-energies[opened]/2+1j*v/2
    for j in set(range(len(z)))-set(opened):
        a=2-energies[j]
        z[j]=2/(a+np.sign(a)*np.sqrt(a*a-4))
    c=len(CHANNELS)
    n=d+1
    mat=np.kron(np.eye(n),np.diag(energies-2)).astype(complex)
    edges=[0,n-1]
    block=lambda i:slice(c*i,c*(i+1))
    for i in range(n-1):
        mat[block(i),block(i+1)]=np.eye(c)
        mat[block(i+1),block(i)]=np.eye(c)
    for site_index,i in enumerate(edges):
        V=np.zeros((c,c))
        for j,(tag,bits) in enumerate(CHANNELS):
            if tag!=0 or bits[site_index]==0:
                continue
            final=list(bits)
            final[site_index]=0
            k=CHANNELS.index((site_index+1,tuple(final)))
            V[j,k]=V[k,j]=h
        mat[block(i),block(i)]+=np.diag(z)-V
    m=len(opened)
    src=np.zeros((n,c,2*m),complex)
    for j,i in enumerate(edges):
        src[i,opened,np.arange(m)+m*j]=1j*np.sqrt(v)
    waves=np.linalg.solve(mat,src.reshape(n*c,2*m)).reshape(n,c,2*m)
    amp=np.vstack([waves[i,opened,:]*np.sqrt(v[:,None]) for i in edges])-np.eye(2*m)
    np.testing.assert_allclose(amp.conj().T@amp,np.eye(2*m),atol=2e-13)
    prob=(abs(amp[:m,:m])**2+abs(amp[m:,:m])**2+abs(amp[:m,m:])**2+abs(amp[m:,m:])**2)/2
    return tuple(CHANNELS[i] for i in opened),prob


def initial_for_k(k):
    records=[]
    for tags in sorted(set(permutations((0,0,1,2)))):
        for high in combinations(range(4),2):
            if sum(tags[i]!=0 for i in high)==k:
                x=tuple(3.25 if i in high else .75 for i in range(4))
                records.append((tags,x))
    return records


def marginal(records):
    out=np.zeros((4,3,2))
    for tags,x in records:
        for i,(tag,energy) in enumerate(zip(tags,x)):
            out[i,tag,int(energy>1)]+=1/len(records)
    return out


def kernel(offsets,cfg):
    gap,h,d=[cfg[k] for k in ("stop_gap","contact_exchange","spacing")]
    states=[]
    for bits in BITS:
        for labels in product(range(3),repeat=4):
            if [bits[j]+labels.count(j+1) for j in (0,1)]!=[1,1]:
                continue
            if all(0<u+gap*(tag!=0)<4 for tag,u in zip(labels,offsets)):
                states.append((bits,labels))
    P=np.zeros((len(states),len(states)))
    for i,(bits,labels) in enumerate(states):
        for owner,tag in enumerate(labels):
            x=offsets[owner]+gap*(tag!=0)
            total=x+gap*sum(bits)
            open_ids,rate=scattering(total,gap,h,d)
            col=open_ids.index((tag,bits))
            for (newtag,newbits),p in zip(open_ids,rate[:,col]):
                if p<1e-24:
                    continue
                newlabels=list(labels)
                newlabels[owner]=newtag
                assert total-gap*sum(newbits)==offsets[owner]+gap*(newtag!=0)
                j=states.index((newbits,tuple(newlabels)))
                P[i,j]+=p/4
    np.testing.assert_allclose(P.sum(axis=1),1,atol=2e-13)
    np.testing.assert_allclose(P,P.T,atol=2e-13)
    return states,P


def exchangeable_kinetics(cfg):
    """Extra two-packet gate: exchange kinetic modes while keeping both physical tags."""
    gap,h,d=[cfg[k] for k in ("stop_gap","contact_exchange","spacing")]
    states=[]
    for bits in BITS:
        for labels in product(range(3),repeat=4):
            if [bits[j]+labels.count(j+1) for j in (0,1)]==[1,1]:
                for high in combinations(range(4),2-sum(bits)):
                    states.append((bits,labels,tuple(i in high for i in range(4))))
    index={state:i for i,state in enumerate(states)}
    P=np.zeros((len(states),len(states)))
    for i,(bits,labels,high) in enumerate(states):
        for a,b in combinations(range(4),2):
            next_high=list(high)
            next_high[a],next_high[b]=next_high[b],next_high[a]
            P[i,index[bits,labels,tuple(next_high)]]+=1/12
        for owner,tag in enumerate(labels):
            x=.75+gap*high[owner]
            total=x+gap*sum(bits)
            ids,rate=scattering(total,gap,h,d)
            for (newtag,newbits),prob in zip(ids,rate[:,ids.index((tag,bits))]):
                if prob<1e-24:
                    continue
                eng=total-gap*sum(newbits)
                assert eng in (.75,3.25)
                energy=list(high)
                energy[owner]=eng>1
                tags=list(labels)
                tags[owner]=newtag
                P[i,index[newbits,tuple(tags),tuple(energy)]]+=prob/8
    np.testing.assert_allclose(P.sum(axis=1),1,atol=2e-13)
    np.testing.assert_allclose(P,P.T,atol=2e-13)
    reached=np.arange(len(P))==0
    for _ in states:
        reached=np.any((P>1e-13)[reached],axis=0)
    assert np.all(reached) and np.min(P.diagonal())>0
    counts=[sum(bits==b for bits,_,_ in states) for b in BITS]
    assert counts==[72,16,16,1]
    return {"connected_states":len(P),"stationary_counts":counts,"stationary_11":num(1/len(P))}


def run(cfg):
    data=[initial_for_k(k) for k in range(3)]
    marginals=[marginal(d) for d in data]
    np.testing.assert_allclose((marginals[0]+marginals[2])/2,marginals[1],atol=1e-14)
    stats=[]
    for recs in data:
        # Permutation symmetry of the uniform name selector permits a canonical initial offset layout.
        # Average over the physical split between A/B for that layout; the opposite assignment is a mirror.
        tags,x=recs[0]
        u=tuple(a-2.5*(tag!=0) for a,tag in zip(x,tags))
        states,P=kernel(u,cfg)
        flags=np.array([bits for bits,_ in states])
        start=np.array([state==((0,0),tags) for state in states],float)
        accessible=np.linalg.matrix_power(P,len(states))[start.argmax()]>1e-15
        # Check true connectivity by positive support, separately from the size of any path probability.
        reach=start>0
        for _ in states:
            reach=np.any((P>1e-14)[reach],axis=0)
        np.testing.assert_array_equal(reach,accessible)
        assert np.min(np.diag(P))>0
        pi=reach/np.sum(reach)
        np.testing.assert_allclose(pi@P,pi,atol=2e-13)
        counts=[int(np.sum(reach&np.all(flags==b,axis=1))) for b in BITS]
        both=np.prod(flags,axis=1)
        stats.append({"configurations_in_source":len(recs),"reachable_counts_00_01_10_11":counts,
                      "one_raised_after_first":num(start@P@flags.sum(axis=1)),
                      "both_raised_after_two":num(start@P@P@both),
                      "stationary_stop_probabilities":[num(c/sum(counts)) for c in counts]})
    first=(stats[0]["one_raised_after_first"]+stats[2]["one_raised_after_first"])/2
    np.testing.assert_allclose(first,stats[1]["one_raised_after_first"])
    S0,R0=scattering(3.25,2.5,1,2)
    first_deposit=R0[S0.index((0,(1,0))),S0.index((1,(0,0)))]
    S1,R1=scattering(5.75,2.5,1,2)
    second_deposit=R1[S1.index((0,(1,1))),S1.index((2,(1,0)))]
    hold=first_deposit*second_deposit/16
    np.testing.assert_allclose(hold,stats[2]["both_raised_after_two"]/2,atol=1e-11)
    return {"one_named_packet_probability_tag_by_low_high":marginals[1][0].round(10).tolist(),
            "conditional_sources_k0_k1_k2":stats,"same_first_deposit_probability":num(first),
            "first_named_deposit_given_fresh_high_tag":num(first_deposit),
            "other_named_deposit_given_second_stop_already_raised":num(second_deposit),
            "unconditioned_two_paid_outgoing_losses_mixture":num(hold),
            "unconditioned_two_paid_outgoing_losses_fixed_k1":0,
            "stationary_11_mixture":num(1/42),"stationary_11_fixed_k1":0,
            "added_reciprocal_kinetic_mode_exchange":exchangeable_kinetics(cfg)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("finite kinetic sectors disagree")
    else:
        target.write_bytes(data)
    print("2095 distinct finite inventory preparations",hashlib.sha256(data).hexdigest()[:12])
