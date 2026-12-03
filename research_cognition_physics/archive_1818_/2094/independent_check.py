"""Address histories can agree for distinct nonthermal particle fluxes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from runpy import run_path
import numpy as np

HERE=Path(__file__).resolve().parent


def swap_probability(x,gap,h,d):
    v=math.sqrt(x*(4-x))
    y=x-gap
    assert y<0
    root=math.sqrt(y*(y-4))
    ev=2/(2-y+root)
    diagonal=-h*h/root
    cross=diagonal*ev**d
    denominator=(1+1j*diagonal/v)**2+(cross/v)**2
    return 2*(cross/v)**2/abs(denominator)**2


def moments(beta,gap,h,d,edges,order):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    cols=[]
    for l,r in zip(edges,edges[1:]):
        a=np.zeros(3)
        for z,w in zip(nodes,weights):
            x=(l+r)/2+z*(r-l)/2
            base=beta*math.exp(-beta*x)/(-math.expm1(-4*beta))
            a+=w*(r-l)/2*base*np.array([1,x,swap_probability(x,gap,h,d)])
        cols.append(a)
    return np.array(cols).T


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    parent=json.loads((HERE/cfg["contact_parameters"]).read_bytes())
    engine=run_path(str(HERE/cfg["scattering_source"]))
    gap,h,d=parent["stop_gap"],parent["exchange"],parent["d"]
    beta=cfg["beta_times_J"]
    act=np.array(cfg["bath_tag_activities"][0],float)
    assert gap==2.5 and h==1 and d==2 and beta==.7
    edges=np.array([1.6,1.8,2.,2.2,2.4])
    assert edges[0]>4-gap and edges[-1]<gap
    A=moments(beta,gap,h,d,edges,40)
    A2=moments(beta,gap,h,d,edges,24)
    np.testing.assert_allclose(A,A2,rtol=0,atol=2e-15)
    minors=np.array([(-1)**j*np.linalg.det(np.delete(A,j,axis=1)) for j in range(4)])
    v=minors/max(abs(minors))
    if v[1]>0:v=-v
    assert v[1]==-1 and np.max(abs(A@v))<1e-13
    bits=engine["BITS"]
    # Directly integrate all 48 tag/word probabilities on the four changed bands.
    arrays=[]
    nodes,weights=np.polynomial.legendre.leggauss(18)
    for l,r in zip(edges,edges[1:]):
        tensor=np.zeros((3,4,4))
        for zv,w in zip(nodes,weights):
            x=(l+r)/2+zv*(r-l)/2
            base=beta*math.exp(-beta*x)/(-math.expm1(-4*beta))
            factor=w*(r-l)/2*base
            for n0 in range(3):
                ids,S=engine["exact"](x+n0*gap,h,gap,d)
                n=len(ids)
                T=(abs(S.reshape(2,n,2,n))**2).sum(axis=(0,2))/2
                for col,(tag,word) in enumerate(ids):
                    if sum(word)!=n0:continue
                    for row,(_,end) in enumerate(ids):
                        tensor[tag,bits.index(end),bits.index(word)]+=factor*T[row,col]
                    if tag==2 and word==(1,0):
                        dest=ids.index((1,(0,1)))
                        assert abs(T[dest,col]-swap_probability(x,gap,h,d))<1e-12
        arrays.append(tensor)
    delta_kernel=np.einsum("j,jabc->abc",v,np.array(arrays))
    assert np.max(abs(delta_kernel))<2e-13
    odds=(act[1:]/act[0])*math.exp(-beta*gap)
    pi10=odds[0]/np.prod(1+odds)
    pi= np.prod(odds**np.array(bits),axis=1)/np.prod(1+odds)
    rows=[]
    for label,mul in [("plus",1+.8*v),("minus",1-.8*v)]:
        assert min(mul)>0
        rows.append(dict(flux=label,amplitudes=mul.tolist(),
                         outgoing_in_bin=mul[1]*A[0,1],
                         tag_B_10_to_tag_A_01_in_bin=pi10*act[2]/act.sum()*mul[1]*A[2,1],
                         conversion_in_bin_given_tag_B_and_10=mul[1]*A[2,1]))
    diff=rows[1]["outgoing_in_bin"]-rows[0]["outgoing_in_bin"]
    assert math.isclose(rows[1]["outgoing_in_bin"]/rows[0]["outgoing_in_bin"],9)
    beta2=1.1
    altact=(act[1:]/act[0])*math.exp((beta2-beta)*gap)
    means=lambda b: 1/b-4/math.expm1(4*b)
    return dict(centers_and_units=dict(beta_J=beta,stop_gaps_J=gap,edges=edges.tolist(),
                    total_flux_normalized=1,mean_kinetic_J=means(beta),activities=act.tolist()),
                kinetic_number_energy_and_exchange_by_window=A.tolist(),
                null_residue_weights=v.tolist(),full_address_kernel_difference_below=2e-13,
                stationary_stop_populations_00_01_10_11=pi.tolist(),candidates=rows,
                thermal_spectral_probability_in_same_bin=A[0,1],
                rate_difference=diff,sharp_given_matched_response_ratio=9,
                independent_arrivals_sufficient_per_candidate_for_1pct=math.ceil(2*math.log(100)/diff**2),
                thermal_beta_ambiguity=dict(other_beta_J=beta2,
                    other_activity_A_B=altact.tolist(),other_mean_kinetic_J=means(beta2)))


def clean(a):
    if isinstance(a,dict):return {k:clean(v) for k,v in a.items()}
    if isinstance(a,list):return [clean(v) for v in a]
    if isinstance(a,(float,np.floating)):return float(format(a,'.10g'))
    return a

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=clean(calc())
    raw=(json.dumps(data,indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert json.loads(path.read_bytes())==data
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
