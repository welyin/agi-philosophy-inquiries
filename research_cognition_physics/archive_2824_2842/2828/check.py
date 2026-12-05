import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


q=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def calculate():
    cfg=read(q/"inputs.json")
    histories=read(q/cfg["receiver"])["rows"]
    z=cmath.exp(2j*math.pi/3)
    clock=np.diag([1,z,z**2])
    shift=np.roll(np.eye(3),1,axis=0)
    comm=clock@shift@clock.conj().T@shift.conj().T
    np.testing.assert_allclose(comm,z*np.eye(3),atol=1e-14)
    # (triality, integer charge = 3 x electric charge) for calibrated matter.
    charges={"u":(1,2),"d":(1,-1),"scalar_and_receiving_pair":(-1,1),"h_plus":(0,3),"lepton":(0,-3)}
    assert all((t+c)%3==0 for t,c in charges.values())
    eps=cfg["declared_maximum_flux_error_cycles"]
    rows=[]
    for h in histories:
        p=h["population"]
        amp=1-2*p
        delta=cfg["maximum_error_each_thermal_probability"]
        cartesian=2*math.sqrt(2)*delta/amp
        # Invert tomographic quadratures relative to the registered central
        # unwrapped proposal; include errors of both central and competing rows.
        phase_bound=2*math.asin(cartesian)/(2*math.pi)
        assert phase_bound < eps
        rows.append(dict(heat_cos=p+amp*(1-z.real)/2,
                         heat_sin=p+amp*(1-z.imag)/2,
                         phase_reconstruction_error_cycles=phase_bound))
    direct_min=3*((2/3-eps)**2+2*(1/3-eps)**2)
    assert direct_min>cfg["certified_total_magnetic_energy_upper_in_uniform_one_flux_units"]>1
    return dict(reference_cell_flux_cycles=1/3,
                reference_total_flux_in_unit_charge_quanta=1,
                lifted_product_minimum_energy_ideal=2.,
                lifted_product_energy_lower_after_phase_error=direct_min,
                energy_separation_after_upper_bound=direct_min-cfg["certified_total_magnetic_energy_upper_in_uniform_one_flux_units"],
                same_local_phases_lifted_flux_zero=[-2/3,1/3,1/3],
                thermal_rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    val=calculate()
    f=q/"results.json"
    if args.check:
        old=read(f)
        for k in val.keys()-{"thermal_rows"}:np.testing.assert_allclose(val[k],old[k],atol=1e-13)
        for a,b in zip(val["thermal_rows"],old["thermal_rows"]):
            for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-13)
    else:f.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")
    print("2828: compensated center flux, old heat quadratures, magnetic energy gap")
