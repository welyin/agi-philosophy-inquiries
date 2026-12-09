import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def band(p,r):
    return np.arccos(np.clip(np.cos(r)*np.cos(p),-1,1))
def p_at(v,r):
    return np.arcsin(v*np.tan(r)/np.sqrt(1-v*v))
def local_step(p,r,periods,psi):
    e=band(p,r)
    hx=np.sin(r)/np.sin(e); hz=np.cos(r)*np.sin(p)/np.sin(e)
    image=np.stack([hz*psi[:,0]+hx*psi[:,1],hx*psi[:,0]-hz*psi[:,1]],axis=1)
    return np.cos(periods*e)[:,None]*psi-1j*np.sin(periods*e)[:,None]*image

def packet(r,v,cfg):
    size=cfg["grid"];n=cfg["ticks"];dr=cfg["rest_gap"];x0=cfg["origin"]
    p=2*np.pi*np.fft.fftfreq(size); pc=p_at(v,r); span=cfg["packet_rms_momentum"]
    d=np.angle(np.exp(1j*(p-pc)))
    weights=np.exp(-.5*(d/span)**2);weights/=weights.sum()
    angle=np.arctan2(np.sin(r),np.cos(r)*np.sin(p))
    u=np.stack([np.cos(angle/2),np.sin(angle/2)],axis=1)
    state=u*(np.sqrt(weights)*np.exp(-1j*x0*p))[:,None]
    lower=local_step(p,r-dr/2,n,state)
    upper=local_step(p,r+dr/2,n,state)
    coherence=np.vdot(lower,upper)
    means=[]
    for spinor in (lower,upper):
        prob=np.sum(abs(np.fft.ifft(spinor,axis=0,norm="ortho"))**2,axis=1)
        np.testing.assert_allclose(prob.sum(),1.)
        means.append(float(np.arange(size)@prob-x0))
    E=band(pc,r)
    f=np.sin(r)*np.cos(pc)/np.sin(E)
    df=cfg["derivative_step"];slope=(band(pc,r+df)-band(pc,r-df))/(2*df)
    np.testing.assert_allclose([f,slope],[np.sqrt(1-(v/np.cos(r))**2)]*2,rtol=1e-7)
    return dict(rest_energy=r,velocity=v,momentum=pc,infinitesimal_rate=f,
                clock_rate_from_ramsey=-np.angle(coherence)/(n*dr),ramsey_visibility=abs(coherence),
                centroids=means,ideal_relativistic_rate=np.sqrt(1-v*v))
def compute(cfg):
    v=cfg["shared_velocity"];r1,r2=cfg["rest_energies"]
    rows=[packet(r,w,cfg) for r in (r1,r2) for w in (0.,v)]
    # Mixed derivative of the Legendre transform tested at fixed v and independently from momentum.
    eps=cfg["derivative_step"]
    def lag(r,s):
        momentum=p_at(s,r)
        return momentum*s-band(momentum,r)
    points,w=np.polynomial.legendre.leggauss(72)
    rr=(r2+r1)/2+(r2-r1)*points/2
    derivative=-v/np.cos(rr)**2 / np.sqrt(1-(v/np.cos(rr))**2)
    momentum_difference=p_at(v,r2)-p_at(v,r1)
    np.testing.assert_allclose(-w@derivative*(r2-r1)/2,momentum_difference)
    for r in (r1,r2):
        np.testing.assert_allclose(-(lag(r+eps,v)-lag(r-eps,v))/(2*eps),np.sqrt(1-(v/np.cos(r))**2),rtol=1e-7)
    return dict(held_velocity_rows=rows,momentum_difference=momentum_difference,
                velocity_derivative_integral=-w@derivative*(r2-r1)/2)


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
