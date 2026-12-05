"""Elastic geometric and record outputs and inelastic payments on the same local stop."""
import argparse
import hashlib
import json
from math import ceil, comb, exp, log, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def velocity(x):
    return np.sqrt(x*(4-x))


def closed_green(x):
    assert x<0 or x>4
    return np.sign(x-2)/sqrt(x*(x-4))


def read(x, index, gap, g, weights):
    other_x = x+(1 if index else -1)*gap
    G = closed_green(other_x)
    Gp = -abs(other_x-2)/(other_x*(other_x-4))**1.5
    v = velocity(x)
    p, other = weights[index],weights[1-index]
    b = v*(1/g+other*G)
    bp = (2-x)*(1/g+other*G)/v + v*other*Gp
    t = b/(b-1j*p)
    return t, p*p/(b*b+p*p), -p*bp/(b*b+p*p)


def reflection_bounds(band,index,gap,g,weights):
    a,b = band
    near = min(max(2.,a),b)
    vs=[min(velocity(a),velocity(b)),velocity(near)]
    other = weights[1-index]
    off = (1 if index else -1)*gap
    local = [1/g+other*closed_green(x+off) for x in band]
    assert min(local)>0
    blo,bhi = vs[0]*min(local),vs[1]*max(local)
    p = weights[index]
    return [p*p/(bhi*bhi+p*p),p*p/(blo*blo+p*p)]


def update(kinetic,initial,gap,g,weights):
    v1 = velocity(kinetic)
    v2 = velocity(kinetic+gap*(2*initial-1))
    return (2*weights[0]*weights[1]/(v1*v2)) / (
        1/g**2+(weights[initial]/v1+weights[1-initial]/v2)**2)


def reader_certificate(lower_g,upper_e,error):
    # Exact binomial tails at the two worst stationary probabilities.
    for n in range(1,300):
        grid=np.arange(n+1)
        def pmf(p):
            return np.array([comb(n,int(k))*p**int(k)*(1-p)**int(n-k) for k in grid])
        miss=np.r_[0.,np.cumsum(pmf(lower_g))]
        false= np.r_[np.cumsum(pmf(upper_e)[::-1])[::-1],0.]
        for threshold in range(1,n+1):
            if max(miss[threshold],false[threshold])<=error:
                return n,threshold,miss[threshold],false[threshold]
    raise ValueError("No count threshold within the advertised budget")


def tidy(x):
    return float(f"{x:.10g}")


def result():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["hopping"]==1
    g, gap, beta = cfg["attraction"],cfg["stop_gap"],cfg["beta"]
    band=cfg["read_band"]
    weights=[cfg["ground_projection"],1-cfg["ground_projection"]]
    assert 4-gap<band[0]<band[1]<gap
    out=[]
    bounds=[]
    for idx in (0,1):
        t,r,tau=read(2.,idx,gap,g,weights)
        dx=1e-6
        tp=read(2.+dx,idx,gap,g,weights)[0]
        tm=read(2.-dx,idx,gap,g,weights)[0]
        np.testing.assert_allclose(tau,np.angle(tp/tm)/(2*dx),atol=2e-9)
        np.testing.assert_allclose(abs(t)**2+r,1.)
        limits=reflection_bounds(band,idx,gap,g,weights)
        for x in np.linspace(*band,101):
            assert limits[0]-1e-14<=read(x,idx,gap,g,weights)[1]<=limits[1]+1e-14
        bounds.append(limits)
        out.append({"R_at_center":tidy(r),"relative_transmission_delay":tidy(tau),
                    "R_interval_entire_read_band":list(map(tidy,limits))})
    n,k,a,b=reader_certificate(bounds[0][0],bounds[1][1],cfg["both_reader_error"]/cfg["readers"])
    xw=cfg["write_center"]
    pw=update(xw,0,gap,g,weights)
    np.testing.assert_allclose(pw,64/495)
    np.testing.assert_allclose(update(xw-gap,1,gap,g,weights),pw)
    # Tight enough rigorous bound for any write pulse within its whole declared band.
    dx=cfg["write_halfwidth"]
    vlow,vhigh=velocity(xw+dx),velocity(xw-dx)
    assert xw-gap==4-xw
    prod=2*weights[0]*weights[1]
    wlo=prod/(vhigh**2*(1/g**2+1/vlow**2))
    whi=prod/(vlow**2*(1/g**2+1/vhigh**2))
    assert wlo<pw<whi
    lo=(1-whi)*bounds[0][0]+whi*bounds[1][0]
    hi=(1-wlo)*bounds[0][1]+wlo*bounds[1][1]
    # Independently integrate upward and downward collision fluxes in incident kinetic energy.
    x,w=np.polynomial.legendre.leggauss(100)
    norm=beta/(1-exp(-4*beta))
    rates=[]
    for idx,origin in [(0,gap),(1,0.)]:
        energies=origin+(4-gap)*(x+1)/2
        rates.append(norm*(4-gap)/2*np.dot(w,np.exp(-beta*energies)*update(energies,idx,gap,g,weights)))
    np.testing.assert_allclose(rates[0]/rates[1],exp(-beta*gap),atol=1e-14)
    pe=rates[0]/sum(rates)
    row = lambda z: z+(1-z)*rates[0]-z*rates[1]
    entropy = lambda z: -z*log(z)-(1-z)*log(1-z)
    rel = lambda z: z*log(z/pe)+(1-z)*log((1-z)/(1-pe))
    initial=.37
    final=row(initial)
    sigma=entropy(final)-entropy(initial)-beta*gap*(final-initial)
    np.testing.assert_allclose(sigma,rel(initial)-rel(final),atol=1e-12)
    return {"elastic_readouts_ground_excited":out,"all_elastic_for_either_input_on_band":True,
            "two_fresh_readers":{"packets_per_reader":n,"ground_if_reflections_at_least":k,
                                 "max_ground_error_each":tidy(a),"max_excited_error_each":tidy(b)},
            "ground_to_excited_center_write_probability":tidy(pw),
            "write_probability_interval":list(map(tidy,[wlo,whi])),
            "unsorted_next_reflection_center":tidy((1-pw)*out[0]["R_at_center"]+pw*out[1]["R_at_center"]),
            "unsorted_next_reflection_interval":list(map(tidy,[lo,hi])),
            "thermal_collision":{"up_down_flux_ratio":tidy(rates[0]/rates[1]),"excited_stationary_fraction":tidy(pe),
                                 "sample_entropy_production":tidy(sigma)}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(result(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2089 passive read window",hashlib.sha256(data).hexdigest()[:12])
