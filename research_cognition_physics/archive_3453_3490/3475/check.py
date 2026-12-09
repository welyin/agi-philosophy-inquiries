"""Project the original mass-sector response and compare it to actual independent spectral lines."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def branch_gain(x):
    return math.sqrt((5+4*math.cos(2*math.pi/3+x))/3)


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    read=lambda key: json.loads((HERE/cfg[key]).read_bytes())
    old=read("source_602")["source_matching"]
    materials=read("mass_spectrum_645")["same_spectrum_thermal_stress"]
    ys=read("couplings_598")["representation"]["diagnostic_Y"]
    y={k:abs(complex(*v)) for k,v in ys.items()}
    h,s0=old["frozen_phi"][1],old["frozen_phi"][4]
    f0=old["F"]
    beta=cfg["beta"]
    assert beta==old["beta"] and abs(f0-materials["F"])<1e-13
    def masses(n,s):
        factor=n/math.sqrt(f0-(s*s-s0*s0)/6)
        big=y["s"]*s
        mix=math.hypot(big,2*y["nu"]*h)
        return factor*np.array([y[k]*h for k in ("u","d","e")]+[(mix-big)/2,(mix+big)/2])
    m=masses(1.,s0)
    assert np.max(abs(m-np.array(materials["original_masses"])))<1e-12
    weights=np.array(materials["excitation_degeneracy"])/(4*np.cosh(beta*m/2)**2)
    dm=(masses(1.,s0+1e-5)-masses(1.,s0-1e-5))/(2e-5)
    basis=np.stack([m,dm])
    D=(basis*weights)@basis.T
    assert np.max(abs(D-np.array(old["conserved_noise_matrix"])))<2e-10
    perp=D[1,1]-D[0,1]**2/D[0,0]
    first=read("clock")["clock_log_slope"]
    rows=[]
    for port in cfg["singlet_ports"]:
        second=s0*port*first
        effective=first+second*D[0,1]/D[0,0]
        slopes=first+second*dm/m
        residual=beta*second**2*perp
        measured=beta*sum(weights*(m*(slopes-effective))**2)
        assert abs(measured-residual)<1e-13
        j1,j2=slopes[3],slopes[4]
        reconstruction=(j2-j1)/(dm[4]/m[4]-dm[3]/m[3])
        assert abs(reconstruction-second)<1e-10
        finite=[]
        for x in cfg["validation_angles"]:
            values=masses(branch_gain(x),s0*branch_gain(port*x))
            finite.append(dict(x=x,spectral_ratios=(values/m).tolist()))
        rows.append(dict(port=port, scalar_drive=second, thermal_clock=effective,
                         matter_log_slopes=slopes.tolist(), excess_static_deficit=residual,
                         offdiagonal_response=second**2*old["susceptibility_R_zero"][1][1],
                         relative_neutral_log_slope=j2-j1, finite_angles=finite))
    return dict(frozen_masses=m.tolist(), covariance_from_five_lines=D.tolist(),
                thermal_slope_per_singlet=D[0,1]/D[0,0], irreducible_noise_per_unit_singlet=perp, cases=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=calc()
    dest=HERE/"results.json"
    if ap.parse_args().check:
        assert close(result,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
