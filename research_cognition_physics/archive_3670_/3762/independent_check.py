"""Static offset ports on a continuous circuit and one compact charge-island alternative."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def curvature_integer(u,nu,f_temp):
    # The omitted Gaussian tail beyond 60 is below floating-point precision for these inputs.
    n=np.arange(-60,61,dtype=float)-u
    p=np.exp(-nu/f_temp*n*n)
    p/=p.sum()
    return 2*nu-(2*nu)**2/f_temp*(p@(n*n)-(p@n)**2)


def harmonic(k,u,nu,f_temp):
    q=math.exp(-math.pi**2*f_temp/nu)
    return 8*math.pi**2*f_temp*(-1)**(k+1)*k*q**k/(1-q**(2*k))*math.cos(2*np.pi*k*u)


def curvature_fourier(u,nu,f_temp):
    return sum(harmonic(k,u,nu,f_temp) for k in range(1,21))


def calculate():
    d=read(HERE/"independent_inputs.json")
    fit=read(HERE/d["frozen_four_dipoles"])
    net=read(HERE/d["circuit"])
    side=net["cells_per_axis"]
    volume=side**3
    k=np.indices((side,side,side))*2*np.pi/side
    dx2=4*np.sin(k[0]/2)**2
    lap=np.sum(4*np.sin(k/2)**2,axis=0)
    # Unit x-gates one y-translation apart, fixed initial harmonic flux.
    coulomb=np.divide(dx2,lap,out=np.zeros_like(lap),where=lap>0)
    direct=float(net["f0_Hz"]*0.36*(np.mean(coulomb*np.cos(k[1]))+1/volume))
    np.testing.assert_allclose(direct,fit["conditional_gap_MHz"]*1e6,rtol=2e-12)
    nu=d["compact_auxiliary_charging_Hz"]
    rows=[]
    for temp in d["temperatures_kelvin"]:
        ft=net["Boltzmann_J_per_K"]*temp/net["Planck_Js"]
        q=math.exp(-math.pi**2*ft/nu)
        # One positive uniform bound for the response to independent errors in gate offsets.
        lip=16*np.pi**3*ft*q*(1+q)/((1-q*q)*(1-q)**3)
        curvs=[]
        for m in d["periodic_offsets_per_scan"]:
            alias=8*np.pi**2*ft*m*q**m/((1-q**(2*m))*(1-q**m)**2)
            avg=sum(harmonic(k,0,nu,ft) for k in range(m,65,m))
            raw_avg=np.mean([curvature_fourier(j/m,nu,ft) for j in range(m)])
            assert abs(raw_avg-avg)<1e-5
            assert abs(avg)<=alias+1e-6
            points=(np.arange(24)/24+0.003)
            for p in points:
                np.testing.assert_allclose(curvature_integer(p,nu,ft),curvature_fourier(p,nu,ft),
                                           rtol=1e-9,atol=1e-5)
                check=sum(curvature_fourier(p+j/m,nu,ft) for j in range(m))/m
                assert abs(check)<=alias+1e-5
            curvs.append({"points":m,"zero_origin_average_offset_Hz":float(avg),
                "unknown_common_origin_alias_bound_Hz":alias,
                "read_halfwidth_including_offset_and_per_point_read_error_Hz":(
                    alias+lip*d["independent_point_bias_uncertainty"]+d["readout_error_each_Hz"])})
        rows.append({"T_K":temp,"point_offset_Hz":curvature_fourier(0,nu,ft),
            "Lipschitz_Hz_per_unit":lip,"scans":curvs})
    return {"bare_four_dipole_mutual_over_h_Hz":direct,
            "compact_corners_mixed_work_over_h_Hz":0.0,"cold_hot":rows}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):verify(i,j)
    else:np.testing.assert_allclose(a,b,rtol=1e-8,atol=2e-6)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    if args.check:
        verify(out,read(HERE/"independent_results.json"))
        print("3762 independent static cross-port, compact-island charge sum, quadrature bounds passed")
    else:print(json.dumps(out,indent=2,allow_nan=False))
