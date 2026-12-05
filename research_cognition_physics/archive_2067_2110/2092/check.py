"""A single degenerate material triplet pays for a durable two-site record and transfers its phase back."""
import argparse
import hashlib
import json
from itertools import product
from math import ceil,cos,log,sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
BITS=list(product(range(2),repeat=2))
CHANNELS=list(product(range(3),BITS))


def green(x):
    if 0<x<4:
        k=np.arccos(1-x/2)
        return -1j/np.sqrt(x*(4-x)),np.exp(1j*k)
    a=2-x
    root=np.sign(a)*np.sqrt(a*a-4)
    return -1/root,2/(a+root)


def exact(total,h,gap,d):
    # Twelve complete internal channels: travelling tag 0,A,B and both physical stops.
    count=len(CHANNELS)
    sites=(0,d)
    potentials=[]
    for j in (0,1):
        v=np.zeros((count,count))
        for a,(tag,bits) in enumerate(CHANNELS):
            if tag==0 and bits[j]:
                final=list(bits)
                final[j]=0
                b=CHANNELS.index((j+1,tuple(final)))
                v[a,b]=v[b,a]=h
                assert [int(tag==i+1)+bits[i] for i in (0,1)]==[
                    int(j==i)+final[i] for i in (0,1)]
        potentials.append(v)
    V=np.kron(np.diag([1,0]),potentials[0])+np.kron(np.diag([0,1]),potentials[1])
    greens=[green(total-gap*sum(bits)) for tag,bits in CHANNELS]
    G=np.block([[np.diag([u*z**abs(j-k) for u,z in greens]) for k in sites] for j in sites])
    open_ids=[i for i,(u,z) in enumerate(greens) if -u.imag>0]
    cols=[]
    for direction in (1,-1):
        for i in open_ids:
            u,z=greens[i]
            vector=np.zeros((2,count),complex)
            vector[:,i]=[np.sqrt(-u.imag)*z**(direction*j) for j in sites]
            cols.append(vector.ravel())
    B=np.array(cols).T
    S=np.eye(B.shape[1])-1j*B.conj().T@V@np.linalg.solve(np.eye(2*count)-G@V,B)
    np.testing.assert_allclose(S.conj().T@S,np.eye(len(S)),atol=2e-13)
    return [CHANNELS[i] for i in open_ids],S


def pointer(pulse):
    t,r=pulse
    return np.array([abs(r)**2,.5+(t.conjugate()*r).real,.5+(t.conjugate()*r).imag])


def probe(x,bits,h,gap,d):
    G,z=green(x)
    U=h*h*green(x+gap)[0]
    r=G*U/(1-G*U)
    t=1+r
    z2=z**(2*d)
    den=1-r*r*z2
    pulses={(0,0):(1,0),(1,0):(t,r),(0,1):(t,r*z2),
            (1,1):(t*t/den,r+t*t*r*z2/den)}
    return pulses[bits]


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    x,gap,h,d=(cfg[k] for k in ("read_center","stop_gap","exchange","d"))
    half=cfg["read_halfwidth"]
    records=[]
    for bits in BITS:
        ids,S=exact(x+sum(bits)*gap,h,gap,d)
        i=ids.index((0,bits))
        direct,rev=np.split(S[:,i],2)
        tr=np.array([direct[i],rev[i]])
        np.testing.assert_allclose(tr,probe(x,bits,h,gap,d),atol=1e-13)
        np.testing.assert_allclose(sum(abs(tr)**2),1.)
        records.append(pointer(tr))
    sep=min(max(abs(row-other)) for j,row in enumerate(records) for other in records[:j])
    # Interval derivative bounds for the neutral reflection/transmission amplitudes.
    lo,hi=x-half,x+half
    vmin=min(sqrt(lo*(4-lo)),sqrt(hi*(4-hi)))
    vmax=2.
    Umax=h*h/sqrt((lo+gap)*(lo+gap-4))
    Up=h*h*(hi+gap-2)/((lo+gap)*(lo+gap-4))**1.5
    vp=max(abs(2-lo),abs(2-hi))/vmin
    rp=Up/vmin+Umax*vp/vmin**2  # derivative of -iU/(v+iU)
    rmax=Umax/sqrt(vmin**2+Umax**2)
    den=1-rmax**2
    zp=2*d/vmin
    dp=2*rmax*rp+rmax**2*zp
    tp2=2*rp/den+dp/den**2
    rp2=rp+(2*rp*rmax+rp+rmax*zp)/den+rmax*dp/den**2
    # A projector probability changes by at most twice the change of its unit vector.
    L=2*max(np.hypot(tp2,rp2),np.hypot(rp,rp+rmax*zp))
    err=L*half
    assert sep>2*err
    radius=(sep/2-err)*.99
    trials=ceil(log(6/.005)/(2*radius**2))
    xw,xr=(cfg[k] for k in ("write_center","return_center"))
    assert xw-xr==gap
    ids,S=exact(xw,h,gap,d)
    n=len(ids)
    inputs=[ids.index((tag,(0,0))) for tag in (1,2)]
    outputs=[ids.index((0,b)) for b in ((1,0),(0,1))]
    source=np.zeros(2*n,complex)
    source[inputs]=1/sqrt(2)
    outgoing=S@source
    first=outgoing[outputs]
    pass1=np.vdot(first,first).real
    returned=np.array([S[i,j]*a for i,j,a in zip(inputs,outputs,first)])
    both=np.vdot(returned,returned).real
    v=sqrt(xw*(4-xw))
    z=h*h/v**2
    np.testing.assert_allclose([pass1,both],[z/(1+z)**2,(z/(1+z)**2)**2])
    np.testing.assert_allclose(returned[0],returned[1],atol=1e-14)
    w=np.exp(2j*np.pi/3)
    tagA=np.diag([1,w,w*w]).ravel()/sqrt(3)
    tagB=np.diag([1,w*w,w]).ravel()/sqrt(3)
    resolved=(returned[0]*tagA+returned[1]*tagB)/sqrt(both)
    local=np.sum(abs(resolved.reshape(3,3))**2,axis=1)
    np.testing.assert_allclose(local,[2/3,1/6,1/6],atol=1e-13)
    width=cfg["write_halfwidth"]
    vfloor=sqrt((xw+width)*(4-xw-width))
    phi=4*d*width/vfloor
    clean=lambda a:float(f"{a:.10g}")
    return {"labels":["00","01","10","11"],"read_R_Xplus_Yplus":[list(map(clean,x)) for x in records],
            "minimum_max_coordinate_separation":clean(sep),"finite_read_halfwidth":half,
            "per_setting_spectral_systematic_bound":clean(err),"shots_per_setting_for_one_reader_error_0.005":trials,
            "one_forward_converted":clean(pass1),"two_forward_conversions":clean(both),
            "conditional_final_single_leg_address":list(map(clean,local)),
            "incoherent_mixture_first_address":clean(1/3),
            "finite_write_and_return_band_conditional_first_address_lower":clean((1+cos(phi))/3)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2092 two local charges",hashlib.sha256(data).hexdigest()[:12])
