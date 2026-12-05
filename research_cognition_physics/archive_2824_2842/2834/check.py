import argparse
import json
import math
from pathlib import Path

import numpy as np


root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def calculate():
    s=read(root/"inputs.json")
    low=read(root/s["mass_source"])["light_neutral_masses_eV"][0]
    ell=s["ell_num"]/int(s["ell_den"])
    eold=s["planck_energy_GeV"]*math.sqrt(s["old_curvature_coupling"]/(8*math.pi))
    ell_phys=ell/low
    t=ell_phys*s["hbar_eV_s"]
    L=eold*1e9/low
    band=s["individual_clock_energy_bandwidth_GeV"]*1e9
    x=band*ell_phys/2
    contrast=s["target_signed_probability_separation"]
    required=2*math.asin(contrast)/ell_phys
    n_joint=math.ceil(required/band)
    # log cos(x) evaluated without catastrophic loss at x ~ 4e-8.
    logcos=math.log1p(-2*math.sin(x/2)**2)
    n_product=math.ceil(math.log1p(-contrast**2)/(2*logcos))
    def products(n):
        return math.sqrt(-math.expm1(2*n*logcos))
    assert math.sin(n_joint*x)>=contrast>math.sin((n_joint-1)*x)
    assert products(n_product)>=contrast>products(n_product-1)
    return dict(old_energy_unit_GeV=eold,old_receiver_gap_GeV=eold*s["old_thermal_energy_gap"],
                scale_L=L,proper_cap_seconds=t,light_crossing_length_m=ell_phys*s["hbar_c_eV_m"],
                maximum_one_clock_probability_difference=math.sin(x),minimum_total_bandwidth_GeV=required/1e9,
                optimistic_entangled_clocks=n_joint,optimistic_product_clocks_with_joint_readout=n_product,
                minimum_chart_window_single_clock=2*math.asin(contrast)*low/band,
                enlargement_factor_for_same_single_clock=required/band)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    d=calculate()
    f=root/"results.json"
    if args.check:
        old=read(f)
        for k in d:np.testing.assert_allclose(d[k],old[k],rtol=3e-12,atol=0)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2834: one physical Newton calibration, two endpoint energies and an exact finite-clock cost")
