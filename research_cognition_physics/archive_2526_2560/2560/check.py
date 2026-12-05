"""Curvature-only windows for the named accelerated observer in round 2558."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
OLD = ROOT.parent/"2558"
BASE = json.loads((OLD/"inputs.json").read_text(encoding="utf-8"))
MODEL = runpy.run_path(str(OLD/"check.py"))


def calibrated_bound():
    ns = CFG["calibration_bins"]
    amp = BASE["holdout_phi_amplitude"]
    scans = MODEL["electronic_readings"](ns,BASE["synthetic_coupling_coefficients"],
                                         BASE["curvature_meter_absolute_error"])
    _,c,d = MODEL["invert"](scans)
    windows = CFG["early_windows_u"]
    lo,hi = windows[0][0],windows[1][1]
    angle = math.pi*max(abs(lo-.5),abs(hi-.5))
    smin,cmax = math.cos(angle),math.sin(angle)
    zmin = amp*smin**4
    grid=scans[0]
    selected=(grid[1:]>=zmin)&(grid[:-1]<=amp)
    de=[d[selected,0].min(),d[selected,1].max()]
    ce=[c[selected,0].min(),c[selected,1].max()]
    speed2=(4*amp*math.pi*cmax)**2
    acceleration=4*amp*math.pi**2
    upper_acc=acceleration*smin**2*(4*cmax*cmax-1)
    assert upper_acc<0 and de[0]>0 and ce[0]>0
    rlo,rhi=-de[1]*acceleration,ce[1]*speed2+de[0]*upper_acc
    assert rlo<rhi<0
    width_min=windows[1][0]-windows[0][1]
    def inverse_sinhc(z): return z/math.sinh(z)
    permitted=[inverse_sinhc((hi-lo)*math.sqrt(-rlo/2)),
               inverse_sinhc(width_min*math.sqrt(-rhi/2))]
    return rlo,rhi,permitted,ce,de


def direct_fundamentals(samples,max_step):
    """Two independent Jacobi solutions; hidden f used only in this held-out calculation."""
    amp=BASE["holdout_phi_amplitude"]
    f0,m,n=BASE["synthetic_coupling_coefficients"]
    def rhs(u, y):
        z,vel,acc=MODEL["pulse"](u,amp)
        curvature=((1+2*n)*vel**2+(m+2*n*z)*acc)/(f0+m*z+n*z*z)
        return np.array([y[1],-curvature*y[0]/2,y[3],-curvature*y[2]/2])
    y=np.array([1.,0.,0.,1.])
    last=CFG["early_windows_u"][0][0]
    solution={}
    for u in sorted(set(samples)):
        pieces=max(1,math.ceil((u-last)/max_step))
        h=(u-last)/pieces
        for j in range(pieces):
            pos=last+j*h
            qa=rhs(pos,y)
            qb=rhs(pos+h/2,y+h*qa/2)
            qc=rhs(pos+h/2,y+h*qb/2)
            qd=rhs(pos+h,y+h*qc)
            y=y+h*(qa+2*qb+2*qc+qd)/6
        assert abs(y[0]*y[3]-y[1]*y[2]-1)<1e-11
        solution[u]=y.copy()
        last=u
    return solution


def direct_signal(order,max_step):
    axes,weights=np.polynomial.legendre.leggauss(order)
    a,gap=CFG["acceleration"],CFG["detector_gap"]
    batches=[]
    for left,right in CFG["early_windows_u"]:
        batch=[]
        for axis,weight in zip(axes,weights):
            p=(1+axis)/2
            u=left+(right-left)*p
            switch=math.exp(4-1/(p*(1-p)))
            batch.append((u,weight*switch*(right-left)/(2*a*u)))
        batches.append(batch)
    sols=direct_fundamentals([u for batch in batches for u,_ in batch],max_step)
    num=den=0.
    for v,wv in batches[0]:
        for u,wu in batches[1]:
            ls=math.log(u/v)
            factor=wu*wv*math.cos(gap*ls/a)/math.sinh(ls/2)**2
            dv=sols[v][0]*sols[u][2]-sols[v][2]*sols[u][0]
            den+=factor
            num+=factor*(u-v)/dv
    return num/den


def report():
    rlo,rhi,band,c,d=calibrated_bound()
    controls=CFG["early_windows_u"]
    a,gap=CFG["acceleration"],CFG["detector_gap"]
    phase=gap/a*math.log(controls[-1][-1]/controls[0][0])
    assert phase<math.pi/2 and controls[0][0]*CFG["late_scale"]>1
    direct=direct_signal(CFG["quadrature_order"],CFG["direct_max_step"])
    fine=direct_signal(2*CFG["quadrature_order"],CFG["direct_max_step"]/2)
    assert abs(fine-direct)<1e-9 and band[0]<fine<band[1]<1
    # Inverse-square scale test: after fixing b^2 by the quadratic term,
    # the fourth-order invariant is (1-gamma^2)^2/2, including imaginary gamma.
    for gamma2 in (-3,0,.5,1,2):
        b2=(1+gamma2)/2
        assert abs((1+gamma2**2-2*b2**2)-(1-gamma2)**2/2)<1e-14
    vals={"round":2560,"calibration_bins":CFG["calibration_bins"],
          "all_gap_phase_max_rad":phase,"scan_C_range":list(c),"scan_D_range":list(d),
          "curvature_interval":[rlo,rhi],"early_to_late_cross_signal_interval":band,
          "minimum_fractional_separation":1-band[1],"direct_wavepacket_cross_signal_ratio":fine,
          "late_flat_ratio":1}
    return {k:[round(float(y),10) for y in v] if isinstance(v,list) else
            round(float(v),10) if isinstance(v,float) else v for k,v in vals.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=json.dumps(report(),sort_keys=True,indent=2)+"\n"
    target=ROOT/"results.json"
    if parser.parse_args().check:
        if target.read_text(encoding="utf-8")!=out: raise SystemExit("2560 result drift")
    else:
        target.write_text(out,encoding="utf-8")
    print("2560 main",hashlib.sha256(out.encode()).hexdigest()[:12])
