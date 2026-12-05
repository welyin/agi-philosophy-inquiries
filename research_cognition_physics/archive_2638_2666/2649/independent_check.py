"""Independent spatial quadratures for the registered cavity and a static radiation shell."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def tm_mask():
    nodes,w=np.polynomial.legendre.leggauss(44)
    t=(1+nodes)*np.pi/2
    ww=np.outer(w/2,w/2)
    a,b=t[:,None],t[None,:]
    wxy=np.sin(a)**2*np.sin(b)**2
    # z integral of sin(pi*z)^2 is 1/2, unmasked z integral is one.
    modes=[]
    for m,n in ((2,1),(1,2)):
        k=np.hypot(m,n)
        modes.append(np.array([np.sin(m*a)*np.sin(n*b),
                               n/k*np.sin(m*a)*np.cos(n*b),
                               -m/k*np.cos(m*a)*np.sin(n*b)]))
    normalization=np.sum(ww*np.sum(modes[0]**2,axis=0))
    matrix=np.array([[np.sum(ww*wxy*np.sum(f*g,axis=0))/(2*normalization)
                      for g in modes] for f in modes])
    pieces=[np.sum(ww*wxy*component**2)/(2*normalization) for component in modes[0]]
    assert np.max(abs(matrix-7/40*np.eye(2)))<1e-13
    assert np.max(abs(np.array(pieces)-np.array([3/32,1/160,3/40])))<1e-13
    return {"diagonal_energies":np.diag(matrix).tolist(),"cross":float(matrix[0,1]),
            "TM210_electric_Bx_By":pieces}


def shell():
    # Normalize E_rad=1,R=1. Interior pV=1/3, surface tension times area=1/2.
    mu,wm=np.polynomial.legendre.leggauss(48)
    wm=wm/2
    s,wr=np.polynomial.legendre.leggauss(48)
    r,wr=(1+s)/2,wr/2
    shell_energy_change=0.37
    points={}
    for x in [0.,.63,float(np.pi),5.2]:
        shell_w=np.cos(x*mu)
        bulk=float(np.sum(3*r[:,None]**2*wr[:,None]*wm*np.cos(x*r[:,None]*mu)))
        area=float(wm@shell_w)
        bulkzz=bulk/3
        shellzz=-.5*np.sum(wm*(1-mu**2)*shell_w)
        # Trace of the two tangential tensions is -2*tau.
        stress_trace=bulk-area
        total_energy=bulk+shell_energy_change*area
        q=total_energy-stress_trace
        assert abs(shellzz+bulkzz)<1e-13
        pred_area=1 if x==0 else np.sin(x)/x
        pred_bulk=1 if x==0 else 3*(np.sin(x)-x*np.cos(x))/x**3
        assert abs(area-pred_area)<1e-13 and abs(bulk-pred_bulk)<1e-13
        assert abs(q-shell_energy_change*area-pred_area)<1e-13
        points[str(round(x,8))]={"weighted_photon_energy":bulk,
                                "weighted_shell_stress_after_energy_subtraction":q-shell_energy_change*area,
                                "weighted_total_Q_including_shell_storage":q,
                                "weighted_delta_E_total":total_energy,
                                "radiation_Tzz":bulkzz,"wall_Tzz":shellzz,
                                "total_Tzz":bulkzz+shellzz}
    atol_support=np.pi*0.01/2
    assert 3/np.pi**2>2*(atol_support+.02)
    return {"relative_shell_energy_change":shell_energy_change,"samples":points,
            "difference_at_kr_pi":3/np.pi**2,"one_percent_shell_width_shape_bound":atol_support}


def tidy(obj):
    if isinstance(obj,dict): return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list): return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)): return round(float(obj),9)
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=tidy({"round":2649,"original_rectangle":tm_mask(),"spherical_crosscheck":shell()})
    path=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()