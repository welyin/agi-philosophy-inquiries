"""Direct mutual Newton force of two finite volumes, Fourier projected over the rotor angle."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def nodes(n,lo,hi):
    x,w=leggauss(n)
    return lo+(hi-lo)*(1+x)/2,w*(hi-lo)/2


def compute(cfg,d,n):
    center=np.array([np.cos(cfg["angle_rad"]),np.sin(cfg["angle_rad"]),0.])
    axis=np.array([-center[1],center[0],0.])
    # Each mirror integration weight is a fraction of the mirror mass.
    h,wh=nodes(n,-cfg["mirror_length_m"]/2,cfg["mirror_length_m"]/2)
    r,wr=nodes(n,0,cfg["mirror_radius_m"])
    theta=2*np.pi*np.arange(6*n)/(6*n)
    hh,rr,th=np.meshgrid(h,r,theta,indexing="ij")
    mirror=np.array([hh,rr*np.cos(th),rr*np.sin(th)]).reshape(3,-1).T
    weights=np.broadcast_to(wh[:,None,None]*(wr*r)[None,:,None],rr.shape).flatten()
    weights/=weights.sum()
    r,wr=nodes(n,cfg["active_inner_m"],cfg["active_outer_m"])
    depth,wd=nodes(n,-cfg["active_thickness_m"]/2,cfg["active_thickness_m"]/2)
    r,z=np.meshgrid(r,depth,indexing="ij")
    mass=(cfg["active_density_kg_m3"]*(wr*r[:,0])[:,None]*wd[None,:]).ravel()
    angles=2*np.pi*np.arange(12*n)/(12*n)
    ring=[]
    for phi in angles:
        src=(d+r.ravel()*np.cos(phi))[:,None]*center + z.ravel()[:,None]*axis
        src[:,2]+=r.ravel()*np.sin(phi)
        dx=src[:,None,:]-mirror[None,:,:]
        inverse_cubed=(dx*dx).sum(axis=-1)**(-1.5)
        ring.append(cfg["G_SI"]*np.sum(mass[:,None]*weights*(dx[:,:,0]*inverse_cubed)))
    results={}
    for m in cfg["drive_harmonics"]:
        # Two opposed equal sectors. This is a cosine amplitude, twice the complex-series coefficient.
        mask_integral=4*np.sin(m*cfg["opening_angle_rad"]/2)/m if m%2==0 else 0.
        if abs(mask_integral)<1e-14:
            mask_integral=0.
        signed=2*mask_integral*np.mean(ring*np.exp(-1j*m*angles))
        assert abs(signed.imag)<1e-20
        results[str(m)]={"acceleration_real_coefficient":float(signed.real),
                         "h_times_signal_frequency_squared":float(abs(signed)/(cfg["arm_length_m"]*(2*np.pi)**2))}
    return results


def run():
    cfg=json.loads((HERE/"independent_inputs.json").read_bytes())
    out={}
    for i,d in enumerate(cfg["distances_m"]):
        low,high=(compute(cfg,d,n) for n in cfg["quadrature_orders"])
        for m in cfg["drive_harmonics"]:
            k=str(m)
            np.testing.assert_allclose(low[k]["acceleration_real_coefficient"],high[k]["acceleration_real_coefficient"],
                                       rtol=9e-4,atol=2e-23)
        fundamental=high["2"]["h_times_signal_frequency_squared"]
        relative=fundamental/cfg["published_simple_h_times_frequency_squared"][i]-1
        assert abs(relative)<.001
        out[str(d)]={"harmonics":high,"fractional_difference_vs_published_volume_sum":relative,
                     "sixth_to_second_mirror_displacement_at_one_rotation_rate":
                         high["6"]["h_times_signal_frequency_squared"]/fundamental/9}
    return out


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=1e-30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run();path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3292 direct finite mirror and rotor integration and higher harmonics verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
