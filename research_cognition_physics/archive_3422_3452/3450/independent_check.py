"""Off-axis Fourier pilot, source-free phase saddle and positive BdG packet shifts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent
L=4096
ETA=1.e-4
SPAN=128
FLIGHT=512


def evaluate(size):
    mat=json.loads((BASE/"../../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    angle=mat["angle"]
    def band(p):
        return 2*(math.cos(angle)*np.sin(p)-math.sin(angle)*np.sin(3*p))
    def velocity(p):
        return 2*(math.cos(angle)*np.cos(p)-3*math.sin(angle)*np.cos(3*p))
    p=np.pi*((np.arange(size)+.5)/size-.5)
    k=2*math.pi/L
    f=band(p)
    u=f[:,None,None]
    w=f[None,None,:]
    dx=(band(p+k)-f)[:,None,None]
    bands=[m*m+u*u+f[None,:,None]**2+w*w for m in mat["masses"]]
    g=1.01/sum(np.mean(b**-.5) for b in bands)
    low,high=0.,2.
    for _ in range(52):
        x=(low+high)/2
        if sum(np.mean((b+x)**-.5) for b in bands)>1/g:
            low=x
        else:
            high=x
    gap=math.sqrt(x)
    es=[np.sqrt(b+x) for b in bands]
    kap=.5*sum(np.mean(velocity(p)[:,None,None]**2*(1-u*u/(e*e))/e) for e in es)
    cphase2=sum(np.mean(velocity(p)[:,None,None]**2/e**3) for e in es)/sum(np.mean(e**-3) for e in es)
    phi=np.zeros(L//2+1)
    amp=np.zeros_like(phi)
    for j in range(1,L//2+1,2):
        dz=(band(p+j*k)-f)[None,None,:]
        norm2=dx*dx+dz*dz
        change=2*(u*dx+w*dz)+norm2
        A,B,C=0.,0.,2/g
        for e in es:
            en=np.sqrt(e*e+change)
            total=e+en
            dif=change/total
            # 2(EE'-a.b) in a cancellation-resistant representation.
            twice=(norm2-dif*dif)
            A+=np.mean(twice/total)
            B+=gap*np.mean(dif*dif/(e*en*total))
            C-=2*np.mean((2-(twice/2+2*x)/(e*en))/total)
        assert C>0 and A>B*B/C
        phi[j]=2*ETA*(x-2*gap*B/C)/(g*(A-B*B/C))
        amp[j]=(4*ETA*gap/g-B*phi[j])/C
    space=np.fft.irfft(phi,n=L)
    delta_gap=np.fft.irfft(amp,n=L)
    iz=L//4
    hi,lo=iz+SPAN//2,iz-SPAN//2
    grad=-k*(space[hi]-space[lo])/SPAN
    dgrad=-k*(delta_gap[hi]-delta_gap[lo])/SPAN
    quartet=-2*math.sin(k*SPAN/2)*(space[hi]-space[lo])
    continuum=ETA*(x/g)*k/(2*kap*math.cosh(k*L/4))
    phase_deflect=-.5*FLIGHT**2*SPAN*grad
    probes=[]
    for mass in mat["masses"]:
        carrier=.4
        e=math.sqrt(mass**2+x+band(carrier)**2)
        vy=band(carrier)*velocity(carrier)/e
        probes.append({"mass":mass,"carrier":carrier,"group_speed":vy,
                       "time_to_receiver":FLIGHT/vy,"cross_spot_shift":-.5*(FLIGHT/vy)**2*SPAN
                       *velocity(0)**2*(grad+gap*dgrad/e**2)})
    assert abs(space[iz])<1e-12 and abs(delta_gap[iz])<1e-12
    return {"mesh":size,"clock_stiffness":kap,"phase_speed":math.sqrt(cphase2),
            "material_gap":gap,"continuum_point_mixed_curvature":continuum,
            "finite_clock_quartet":quartet,"quartet_over_area":quartet/SPAN**2,
            "material_clock_at_one_corner":quartet/4,"phase_after_200_clock_ticks":200*quartet,
            "gradient_difference_over_probe_spacing":grad,"gap_gradient_difference_over_spacing":dgrad,
            "phase_double_beam_cross_spot_shift":phase_deflect,"positive_wavepackets":probes,
            "finite_spacing_continuum_gradient":continuum*np.sinh(k*SPAN/2)/(k*SPAN/2)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    lo,hi=evaluate(24),evaluate(32)
    for key in ("finite_clock_quartet","phase_double_beam_cross_spot_shift","clock_stiffness"):
        assert abs(lo[key]/hi[key]-1)<4e-5
    path=BASE/"independent_results.json"
    if args.check:
        saved=json.loads(path.read_text(encoding="utf-8"))
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-16)
        assert same(hi,saved)
        print("3450 independent OK: all Fourier modes of paired bands, saddle clocks and free packets")
    else:
        path.write_text(json.dumps(hi,indent=2)+"\n",encoding="utf-8")
