"""Two null scans, interval inversion, and an independently propagated causal horizon."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def synthetic_scans(z, coefficients):
    """Only the synthetic data generator and the direct holdout use the hidden law."""
    f0, m, n = coefficients
    f = f0+m*z+n*z*z
    c, d = (1+2*n)/f, (m+2*n*z)/f
    return c, (1+2*z)*c+d


def exponential_integral(rate, width):
    return width if abs(rate)<1e-14 else math.expm1(rate*width)/rate


def electronic_readings(n, coefficients, err):
    edges=np.linspace(0.,1.,n+1)
    s0,s1=synthetic_scans(edges,coefficients)
    # The generator certifies monotonic profiles on each bin for this input.
    assert np.all(np.diff(s0)<0) and np.all(np.diff(s1)>0)
    bands0=np.column_stack((s0[1:]-err,s0[:-1]+err))
    bands1=np.column_stack((s1[:-1]-err,s1[1:]+err))
    ends=np.column_stack((s1[[0,-1]]-(1+2*edges[[0,-1]])*s0[[0,-1]]
                            -(2+2*edges[[0,-1]])*err,
                         s1[[0,-1]]-(1+2*edges[[0,-1]])*s0[[0,-1]]
                            +(2+2*edges[[0,-1]])*err))
    return edges,bands0,bands1,ends


def invert(scans):
    edges,c,scan1,ends=scans
    d=np.column_stack((scan1[:,0]-(1+2*edges[1:])*c[:,1],
                       scan1[:,1]-(1+2*edges[:-1])*c[:,0]))
    assert c.min()>0 and ends.min()>0
    integral=np.zeros(2)
    h=np.ones(2)
    for i,width in enumerate(np.diff(edges)):
        for k in (0,1):
            integral[k] += c[i,k]*h[k]*exponential_integral(d[i,k],width)
            h[k] *= math.exp(d[i,k]*width)
    inv_min=integral[0]-ends[1,1]*h[1]+ends[0,0]
    inv_max=integral[1]-ends[1,0]*h[0]+ends[0,1]
    assert 0<inv_min<=inv_max
    return (1/inv_max,1/inv_min), c, d


def pulse(u,amplitude):
    s=math.pi*u
    return (amplitude*math.sin(s)**4,
            amplitude*math.pi*(math.sin(2*s)-.5*math.sin(4*s)),
            2*amplitude*math.pi**2*(math.cos(2*s)-math.cos(4*s)))


def backward_step(x,dx,curvature,length):
    coefficient=-curvature/2
    if abs(coefficient)<1e-14:
        return x-length*dx,dx
    k=math.sqrt(abs(coefficient))
    even=math.cosh(k*length) if coefficient>0 else math.cos(k*length)
    odd=(math.sinh(k*length) if coefficient>0 else math.sin(k*length))/k
    return even*x-odd*dx,even*dx-coefficient*odd*x


def horizon_band(edges,c,d,amplitude):
    count=len(c)
    ticks=4*count
    step=1/ticks
    vmax=1.5*math.pi*amplitude
    amax=4*math.pi**2*amplitude
    jmax=12*math.pi**3*amplitude
    xy=[[1.,0.],[1.,0.]]
    max_r=-math.inf
    for i in reversed(range(ticks)):
        phi,vel,acc=pulse((i+.5)*step,amplitude)
        low=max(0.,phi-vmax*step/2)
        high=min(amplitude,phi+vmax*step/2)
        lo=max(0,int(low*count)-1)
        hi=min(count,int(high*count)+2)
        cmin,cmax=c[lo:hi,0].min(),c[lo:hi,1].max()
        dmin,dmax=d[lo:hi,0].min(),d[lo:hi,1].max()
        pmin=max(0.,vel**2-vmax*amax*step)
        pmax=vel**2+vmax*amax*step
        products=[dd*(acc+sgn*jmax*step/2) for dd in (dmin,dmax) for sgn in (-1,1)]
        rlo=cmin*pmin+min(products)
        rhi=cmax*pmax+max(products)
        max_r=max(max_r,rhi)
        for j,r in enumerate((rhi,rlo)):
            xy[j]=backward_step(*xy[j],r,step)
    # Sufficient no-zero bound from constant coefficient Sturm comparison.
    assert max_r<math.pi**2/2
    return [v[0]**2 for v in xy],max_r


def direct_holdout(coeff,amplitude):
    f0,m,n=coeff
    def rhs(u,state):
        phi,v,acc=pulse(u,amplitude)
        f=f0+m*phi+n*phi**2
        curvature=((1+2*n)*v*v+(m+2*n*phi)*acc)/f
        return np.array([state[1],-.5*curvature*state[0]])
    y=np.array([1.,0.]); cells=1024; h=-1/cells
    for i in range(cells):
        u=1+i*h
        k1=rhs(u,y); k2=rhs(u+h/2,y+h*k1/2)
        k3=rhs(u+h/2,y+h*k2/2); k4=rhs(u+h,y+h*k3)
        y=y+h*(k1+2*k2+2*k3+k4)/6
    return float(y[0]**2)


def solve():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    coeff=cfg["synthetic_coupling_coefficients"]
    amplitude=cfg["holdout_phi_amplitude"]
    measured_area=direct_holdout(coeff,amplitude)
    rows=[]
    for n in cfg["bin_counts"]:
        observed=electronic_readings(n,coeff,cfg["curvature_meter_absolute_error"])
        fband,c,d=invert(observed)
        area,maxr=horizon_band(observed[0],c,d,amplitude)
        assert fband[0]<coeff[0]<fband[1] and area[0]<measured_area<area[1]
        rows.append({"bins":n,"recovered_f_at_zero_interval":[round(s,7) for s in fband],
                     "predicted_initial_over_final_horizon_area":[round(s,7) for s in area],
                     "uniform_curvature_envelope_upper":round(maxr,7)})
    return {"finite_envelopes":rows,"direct_heldout_area_ratio":round(measured_area,8),
            "zero_field_stationary_Wald_density_over_2pi":coeff[0],
            "equal_speed_degeneracy_example":{"common_speed_curvature":1.,
                "with_acceleration_at_phi_zero":[1.,round(1+.4/1.4,8)]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(solve(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert path.read_bytes()==data
        print("2558 main",hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
