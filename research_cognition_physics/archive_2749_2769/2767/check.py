"""Integrate a resolved radial light bundle and predict held-out shell responses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    r0=d["radius"]
    chi0=d["base_chi"]
    x0=d["base_outer_derivative"]
    b0=-chi0/x0
    alpha=4*np.pi*d["alpha_over_4pi"]
    K=alpha/(4*np.pi*r0)
    dm=d["pulse_mass"]
    fluence=-dm/(2*np.pi*r0*r0*b0)
    rows=[]
    for width in d["widths"]:
        stress=fluence/width
        ricci=alpha*stress*(1+d["residual_fraction"])
        q=np.sqrt(ricci/2)
        grid=np.linspace(0,width,101)
        radii=r0*np.cos(q*grid)+x0*np.sin(q*grid)/q
        slopes=x0*np.cos(q*grid)-q*r0*np.sin(q*grid)
        assert np.all(slopes>0)
        tangent_shift=width*d["tangent_drift"]
        delta=-slopes[-1]*(b0+tangent_shift)-chi0
        residual=abs(delta+K*dm)
        epsilon_R=width*abs(ricci-alpha*stress)
        bound=(abs(b0)*(radii[-1]*epsilon_R+abs(alpha)*(radii[-1]-r0)*abs(fluence))/2
               +abs(slopes[-1]*tangent_shift))
        assert residual<=bound+1e-13
        rows.append({"width":width,"measured_change":round(float(delta),9),
                     "absolute_residual":round(float(residual),9),"finite_bound":round(float(bound),9)})
    independent_rows=[]
    shift=d["probe_mass"]-d["base_mass"]
    for scale in d["table_scales"]:
        kappa=scale*K/chi0
        v=1-kappa*shift
        exponent=K/(chi0*kappa)
        expected=chi0*v**exponent
        slope=-K*expected/(chi0*v)
        h=1e-5
        def value_at(m):
            return chi0*(1-kappa*m)**exponent
        assert np.isclose((value_at(h)-value_at(-h))/(2*h),-K)
        assert np.isclose((value_at(shift+h)-value_at(shift-h))/(2*h),slope)
        independent_rows.append({"scale":scale,"baseline_slope":round(float(-K),9),
                                 "predicted_geometry":round(float(expected),9),
                                 "held_out_slope":round(float(slope),9)})
    assert np.isclose(independent_rows[0]["held_out_slope"],-K)
    assert abs(independent_rows[1]["held_out_slope"]+K)>.02
    return {"round":2767,"fluence":round(float(fluence),10),
            "narrow_pulse_prediction":round(float(-K*dm),9),"resolved_pulses":rows,
            "energy_table_predictions":independent_rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2767 main",hashlib.sha256(payload).hexdigest()[:12])
