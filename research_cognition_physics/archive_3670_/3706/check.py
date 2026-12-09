"""Uniform canonical coordinate, integer path parity, standing-mode kick and joint counts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def path_read(path,start,L):
    site=np.array(start,dtype=int)
    accum=np.zeros(3,dtype=int)
    displacement=np.zeros(3,dtype=int)
    for step in path:
        sign=-1 if step.startswith("-") else 1
        axis="xyz".index(step[-1])
        base=site.copy()
        if sign<0: base[axis]-=1
        accum[axis]+=sign*(-1)**int((base.sum()-base[axis])%2)
        site[axis]+=sign
        displacement[axis]+=sign
    assert np.all(displacement%L==0) and np.all(accum%2==0)
    wind=displacement//L
    assert (accum.sum()//2 - (L//2)*wind.sum())%2==0
    return accum,wind


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["neutral"])
    c=read(HERE/cfg["charged"])
    L=dev["cells_per_axis"]
    # Inspect every elementary square including all periodic seam cells.
    for start in itertools.product(range(L),repeat=3):
        for a,b in itertools.combinations("xyz",2):
            x,_=path_read([a,b,"-"+a,"-"+b],start,L)
            assert sorted(abs(x))==[0,2,2]
    straight,_=path_read(cfg["straight_path"],[0,0,0],L)
    detour,_=path_read(cfg["detour_path"],[0,0,0],L)
    partner,_=path_read(cfg["straight_path"],[0,1,0],L)
    assert np.array_equal(straight,[6,0,0]) and np.array_equal(detour,[2,0,0])
    assert not np.any(straight+partner)
    f=dev["f0_Hz"]*math.sqrt(32/3)
    sigma=cfg["uniform_phase_gaussian_std_rad"]
    # Extra audit: full transverse field visibility of a synchronous straight six-link string.
    # Only k_x=0 survives the line sum. The x polarization is then an exact normal mode.
    shells=4*np.sin(np.pi*np.arange(L)/L)**2
    transverse_ratio=np.sqrt([y+w+2*dev["lambda"]*y*w for y in shells for w in shells if y+w>0])
    hv=dev["Planck_Js"]*dev["f0_Hz"]/dev["Boltzmann_J_per_K"]
    rows=[]
    for z in c["z_examples"]:
        unit=z*dev["f0_Hz"]/(2*L**3*f)
        vis=[math.exp(-sigma**2/2-z/(4*L)*np.sum((np.ones_like(transverse_ratio)
             if temperature==0 else 1/np.tanh(hv*transverse_ratio/(2*temperature)))/transverse_ratio))
             for temperature in [0.,c["calibration_temperature_K"]]]
        assert max(vis)<cfg["unit_visibility_lower"]
        rows.append({"electrical_z":z,"straight_one_to_zero_R":unit*straight[0]**2,
                     "detour_one_to_zero_R":unit*detour[0]**2,
                     "two_parallel_one_to_zero_R":0.0,
                     "uncompensated_straight_visibility_vacuum_and_0p12K":vis,
                     "gaussian_reference_kinetic_energy_over_h_Hz":dev["f0_Hz"]*z/(2*L)/(4*sigma**2),
                     "one_wind_mean_uniform_energy_change_over_h_Hz":dev["f0_Hz"]*z/(2*L)})
    err=cfg["signed_count_halfwidth_per_quadrature"]
    assert all(x["straight_one_to_zero_R"]-x["detour_one_to_zero_R"]>2*cfg["selected_mode_zero_to_one_ratio_halfwidth"] for x in rows)
    amin=cfg["unit_visibility_lower"]*cfg["endpoint_success_lower"]
    def trig_range(x,phi,phase):
        low,high=x-phi+phase,x+phi+phase
        vals=[math.cos(low),math.cos(high)]
        for i in range(math.ceil(low/math.pi),math.floor(high/math.pi)+1): vals.append((-1)**i)
        v=[a*y for y in vals for a in (amin,1.)]
        return [max(-1.,min(v)-err),min(1.,max(v)+err)]
    ranges=[]
    for m in cfg["physical_carrier_charge_in_3705_units"]:
        angle=2*math.pi/3+m*cfg["calibrated_positive_unit_flat_phase_rad"]
        width=abs(m)*cfg["flat_calibration_error_rad"]+cfg["optical_centre_error_rad"]+cfg["baseline_phase_error_rad"]
        ranges.append({"charge_m":m,"X_all_start_interval":trig_range(angle,width,0),
                       "Y_all_start_interval":trig_range(angle,width,-math.pi/2)})
    assert ranges[0]["X_all_start_interval"][0] > ranges[1]["X_all_start_interval"][1]
    assert ranges[2]["Y_all_start_interval"][1] < ranges[1]["Y_all_start_interval"][0]
    delta=1-cfg["two_quadrature_confidence"]
    needed=math.ceil(2*math.log(4/delta)/cfg["count_statistical_halfwidth"]**2)
    return {"plaquettes_checked":3*L**3,"loop_kicks_straight":straight.tolist(),
            "loop_kicks_detour":detour.tolist(),"loop_kicks_two_parallel":(straight+partner).tolist(),
            "reference_visibility_one_charge":math.exp(-sigma**2/2),
            "models":rows,"joint_quadratures":ranges,"trials_per_quadrature":needed}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=1e-13,rtol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"results.json"))
        print("3706 winding parity, charge readout, reference and sideband windows verified")
    else:
        print(json.dumps(result,indent=2))
