"""Ordinary 8-site determinant and five-angle quadrature, with independent strip bounds."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def enumerate_cube():
    edges=[(a,b) for a in range(8) for b in range(a) if (a^b).bit_count()==1]
    vertices=set(range(8))
    faces=[{e for e in edges if all(v>>j&1==s for v in e)} for j in range(3) for s in [0,1]]
    match=[1]+[sum(len(set(itertools.chain.from_iterable(p)))==2*k
                    for p in itertools.combinations(edges,k)) for k in range(1,5)]
    cycles=[]
    for bits in itertools.product([0,1],repeat=5):
        path=set()
        for take,face in zip(bits,faces):
            if take:path^=face
        if len(path) not in [6,8]:continue
        points=set(itertools.chain.from_iterable(path))
        seen={next(iter(points))}
        for _ in points:
            seen|=set(itertools.chain.from_iterable(e for e in path if seen.intersection(e)))
        if seen!=points:continue
        assert all(sum(i in e for e in path)==2 for i in points)
        open_end=vertices-points
        remaining=sum(set(e)<=open_end for e in edges)
        cycles.append((len(path),remaining,bits))
    assert match==[1,12,42,44,9] and sum(c[0]==6 for c in cycles)==16 and sum(c[0]==8 for c in cycles)==6
    return match,cycles


def terms(inv,match):
    u=1/inv
    k=u/(1+2*u*u)
    copies=inv**4
    base=sum(m*(-k*k)**j for j,m in enumerate(match))
    return copies,np.array([2*k**4*(1-4*k*k+2*k**4),2*k**6,2*k**6*(1-k*k),
                            2*k**8,-4*k**8])*copies/base


def original_determinant(match,cycles):
    edges=[(a,b) for a in range(8) for b in range(a) if (a^b).bit_count()==1]
    curl=np.zeros((6,len(edges)))
    for axis,side in itertools.product(range(3),[0,1]):
        first=side<<axis
        a,b=1<<((axis+1)%3),1<<((axis+2)%3)
        vertices=[first,first+a,first+a+b,first+b,first]
        for src,dst in zip(vertices,vertices[1:]):
            curl[2*axis+side,edges.index((max(src,dst),min(src,dst)))]=(1 if src>dst else -1)*(2*side-1)
    faces=np.array([.41,-1.23,2.17,-.81,.37])
    link=np.linalg.lstsq(curl[:5],faces,rcond=None)[0]
    full=curl@link
    inv=8
    k=(1/inv)/(1+2/inv**2)
    adj=np.zeros((8,8),complex)
    for (i,j),v in zip(edges,link):
        adj[i,j]=np.exp(1j*v)
        adj[j,i]=adj[i,j].conjugate()
    counts=np.zeros(5)
    counts[0]=sum(np.cos(full))
    counts[4]=np.cos(full[::2])@np.cos(full[1::2])
    for length,edge,bits in cycles:
        counts[1+edge if length==6 else 3]+=math.cos(faces@bits)
    copies,w=terms(inv,match)
    base=sum(m*(-k*k)**j for j,m in enumerate(match))
    error=abs(np.linalg.det(np.eye(8)-k*adj).real-base*(1-w@counts/copies))
    assert error<1e-14
    return error


def quadrature(grid):
    match,cycles=enumerate_cube()
    original_error=original_determinant(match,cycles)
    angles=np.arange(grid)
    assert grid==24
    quadrant=[1.,(math.sqrt(6)+math.sqrt(2))/4,math.sqrt(3)/2,math.sqrt(2)/2,
              .5,(math.sqrt(6)-math.sqrt(2))/4,0.]
    cos=np.array(quadrant+[-c for c in quadrant[-2::-1]]+
                 [-c for c in quadrant[1:]]+quadrant[-2:0:-1])
    sin=cos[(angles-6)%grid]
    mesh=np.ix_(*[angles]*4)
    keys=CFG["inverse_nonbacktracking_hops"]
    params=[terms(i,match) for i in keys]
    sums=np.zeros((len(keys),2))
    power_sums=np.zeros_like(sums)
    wsum=np.zeros(4)
    for first in angles:
        ks=[int(first),*mesh]
        cf=[cos[k] for k in ks]+[cos[sum(ks)%grid]]
        face=sum(cf)
        pair=sum(cf[j]*cf[j+1] for j in [0,2,4])
        obs=-sin[first]*sin[mesh[0]]
        arrays=[np.zeros_like(face) for _ in range(3)]
        for length,edge,bits in cycles:
            phase=sum(k for i,k in zip(bits,ks) if i)
            arrays[edge if length==6 else 2]+=cos[phase%grid]
        s=arrays[0]+arrays[1]
        wilson=np.exp(2*face)
        wsum+=np.array([wilson.sum(),(wilson*obs).sum(),(wilson*s).sum(),(wilson*obs*s).sum()])
        for j,(n,weights) in enumerate(params):
            a=sum(w*features for w,features in zip(weights,[face,*arrays,pair]))
            wt=np.exp(-n*np.log1p(-a/n))
            sums[j]+=[wt.sum(),(wt*obs).sum()]
            power=1/(1-a/n)
            for _ in range(n.bit_length()-1):
                power*=power
            power_sums[j]+=[power.sum(),(power*obs).sum()]
    wsum/=grid**5
    sums/=grid**5
    mean=wsum[1]/wsum[0]
    cov=wsum[3]/wsum[0]-mean*wsum[2]/wsum[0]
    records=[]
    counts=[sum(c[0]==6 and c[1]==j for c in cycles) for j in [0,1]]
    a=2
    ch=math.cosh(a)
    factor=10/math.expm1(a*grid)
    for i,(n,w),(den,num),(pden,pnum) in zip(keys,params,sums,power_sums):
        # Only one axis is continued at a time. Four of six plaquette cosines stay real.
        upper=np.abs(w)@np.array([4+2*ch,counts[0]*ch,counts[1]*ch,6*ch,3*ch**2])
        assert upper<n
        logmax=-n*math.log1p(-upper/n)
        ez=factor*math.exp(logmax)
        bound=(1+ch)*ez/(den-ez)
        power_mean=pnum/pden
        assert abs(power_mean-num/den)<2e-8
        records.append({"copies":n,"mean":num/den,"absolute_trapezoidal_bound":bound,
                        "elementary_power_mean":power_mean,"elementary_roundoff_budget":2e-7,
                        "first_order":mean+2*cov/i**2,"finite_minus_first_order":num/den-(mean+2*cov/i**2)})
    # The Wilson weight and moments are entire; use the same one-variable strip.
    werr=factor*math.exp(2*(4+2*ch))
    m_error=(1+ch)*werr/(wsum[0]-werr)
    s_error=16*(1+ch)*werr/(wsum[0]-werr)
    os_error=16*(1+ch**2)*werr/(wsum[0]-werr)
    cov_error=os_error+16*m_error+s_error
    return {"grid":grid,"matching_numbers":match,"independent_8site_determinant_error":original_error,
            "six_rings_by_complement_edges":counts,"wilson":mean,
            "wilson_quadrature_bound":m_error,"six_cosine_covariance":cov,"covariance_quadrature_bound":cov_error,
            "fully_integrated":records}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:assert math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-13),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=quadrature(24)
    assert min(r["elementary_power_mean"]-r["absolute_trapezoidal_bound"]-r["elementary_roundoff_budget"]
               for r in result["fully_integrated"])>0
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3389 full finite-copy cube quadrature and determinant matching verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
