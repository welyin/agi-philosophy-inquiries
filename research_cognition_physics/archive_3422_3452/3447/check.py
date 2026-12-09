"""Static, self-consistent paired sea, material clock and modulated pair exchange."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def finite_box(material):
    # Two transverse cells in each direction have sin(k_y)=sin(k_z)=0.
    n=12
    sites=np.arange(n)
    k=2*np.pi*sites/n
    angle=material["angle"]
    f=2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    fm=np.roll(f,-1)
    transform=np.exp(1j*np.outer(sites,k))/np.sqrt(n)
    hopping=(transform*f)@transform.conj().T
    z=np.diag([1.,-1.])
    xx=np.array([[0.,1.],[1.,0.]])
    masses=material["masses"]
    d0=.3
    charges=[np.kron(hopping,xx)+np.kron(np.eye(n),m*z) for m in masses]
    g=1/sum(np.mean(1/np.sqrt(m*m+f*f+d0**2)) for m in masses)
    mode=np.cos(2*np.pi*sites/n)
    def energy(params):
        u,v,w=params
        local=1+u*mode
        d=d0+v*mode
        S=np.repeat(np.sqrt(local),4)
        gap=np.kron(np.diag(d),np.kron(np.eye(2),xx))
        value=np.mean(local*d*d/(g*(1+w*mode)))
        for h in charges:
            A=np.kron(h,z)+gap
            value-=2*np.mean(abs(np.linalg.eigvalsh(S[:,None]*A*S[None,:])))
        return value
    origin=np.zeros(3)
    shifts=np.eye(3)*.0002
    hess=np.zeros((3,3))
    for i,a in enumerate(shifts):
        for j,b in enumerate(shifts):
            hess[i,j]=(energy(a+b)-energy(a-b)-energy(-a+b)+energy(-a-b))/(4*a[i]*b[j])
    # Cosine has mean-square 1/2. Normalize to a unit Fourier eigenmode.
    hess*=2
    nn,mix,amp=0.,0.,2/g
    for m in masses:
        e=np.sqrt(m*m+f*f+d0*d0)
        en=np.sqrt(m*m+fm*fm+d0*d0)
        dot=m*m+f*fm+d0*d0
        nn+=2*np.mean((e*en-dot)/(e+en))
        mix+=d0*np.mean((en-e)**2/(e*en*(e+en)))
        amp-=2*np.mean((1+(dot-2*d0**2)/(e*en))/(e+en))
    expected=np.array([[nn,mix,-d0*d0/g],[mix,amp,-2*d0/g],[-d0*d0/g,-2*d0/g,2*d0*d0/g]])
    err=float(np.max(abs(hess-expected)))
    assert err<6e-6,(hess,expected)
    return dict(size=[12,2,2],gap=d0,g=g,energy_trace_hessian=hess.tolist(),
                projector_hessian=expected.tolist(),max_error=err)


def run(config):
    material=json.loads((HERE/config["material"]).read_text(encoding="utf8"))[-1]["root"]
    rows=[]
    for size in config["meshes"]:
        k=np.pi*((np.arange(size)+.5)/size-.5)
        a=material["angle"]
        def band(k):
            return 2*(math.cos(a)*np.sin(k)-math.sin(a)*np.sin(3*k))
        f=band(k)
        vel=2*(math.cos(a)*np.cos(k)-3*math.sin(a)*np.cos(3*k))
        transverse=f[None,:,None]**2+f[None,None,:]**2
        bands=[m*m+transverse+f[:,None,None]**2 for m in material["masses"]]
        gc=1/sum(np.mean(b**-.5) for b in bands)
        for ratio in config["g_over_gc"]:
            g=gc*ratio
            low,high=0.,(4*g)**2
            for _ in range(48):
                x=(low+high)/2
                if sum(np.mean((b+x)**-.5) for b in bands)>1/g:
                    low=x
                else:
                    high=x
            x=(low+high)/2
            gap=np.sqrt(x)
            modes=[]
            kappa=sum(np.mean(vel[:,None,None]**2*(1-f[:,None,None]**2/(b+x))/np.sqrt(b+x))
                      for b in bands)/2
            for length in config["wavelengths"]:
                q=2*np.pi/length
                fnext=band(k+q)[:,None,None]
                f0=f[:,None,None]
                nn,mix,dd=0.,0.,2/g
                for b in bands:
                    e=np.sqrt(b+x)
                    en=np.sqrt(b+x+(fnext**2-f0**2))
                    dot=b+x+(fnext-f0)*f0
                    nn+=2*np.mean((e*en-dot)/(e+en))
                    mix+=gap*np.mean((en-e)**2/(e*en*(e+en)))
                    dd-=2*np.mean((1+(dot-2*x)/(e*en))/(e+en))
                relaxed=nn-mix**2/dd
                src=(x-2*gap*mix/dd)/g
                response=src/relaxed
                assert dd>0 and 0<relaxed<=nn and src>0
                modes.append(dict(wavelength=length,clamped_clock_kernel=nn,
                                  mixed_clock_gap=mix,amplitude_stiffness=dd,
                                  relaxed_clock_kernel=relaxed, effective_energy_source=-src,
                                  rate_per_relative_pair_exchange=response,
                                  clock_phase=config["relative_exchange_amplitude"]*response*config["read_time"],
                                  leading_rate=x/(g*kappa*q*q)))
            assert abs(modes[-1]["leading_rate"]/modes[-1]["rate_per_relative_pair_exchange"]-1)<.002
            rows.append(dict(mesh=size,coupling_ratio=ratio,gap_squared=x,
                             gradient=kappa, uniform_source_derivative=-x/g,modes=modes))
    n=len(config["g_over_gc"])
    for a,b in zip(rows[:n],rows[-n:],strict=True):
        assert abs(a["gradient"]-b["gradient"])<5e-6
        for i,j in zip(a["modes"],b["modes"],strict=True):
            assert abs(i["rate_per_relative_pair_exchange"]/j["rate_per_relative_pair_exchange"]-1)<2e-4
    return dict(ensemble="static fixed positive clock budget, full onsite exchange scaled, per replica",rows=rows,finite_box=finite_box(material))


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(i,j) for i,j in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-10)
    return a==b


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if check:
        assert matches(data,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    for r in data["rows"][-2:]:
        print(r["coupling_ratio"],r["gradient"],[(m["wavelength"],m["clock_phase"]) for m in r["modes"]])
