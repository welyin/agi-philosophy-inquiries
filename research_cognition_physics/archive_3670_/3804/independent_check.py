"""Compensate a mobile probe's two ground energies; hold out local spectra and Boltzmann ratios."""
import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def extract(path,cfg):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["zip_sha256"]
    result={}
    with zipfile.ZipFile(path) as z:
        for key, stem in cfg["profiles"].items():
            arr=np.loadtxt(io.BytesIO(z.read(cfg["root_in_zip"]+stem+".txt")))
            result[key]=arr[:,1].tolist()
            if "y_nm" in result:
                assert np.array_equal(arr[:,0],result["y_nm"])
            else:
                result["y_nm"]=arr[:,0].tolist()
    return result


def solve(cfg,profiles,mass,wall,step):
    positions=np.arange(-wall+step,wall,step)
    v={key:1000*np.interp(positions,profiles["y_nm"],profiles[key]) for key in cfg["profiles"]}
    kinetic=cfg["free_mass_kinetic_meV_nm2"]/(mass*step**2)
    left=positions<0
    right=positions>0
    def ham(values):
        links=np.full(len(values)-1,-kinetic)
        return np.diag(values+2*kinetic)+np.diag(links,1)+np.diag(links,-1)
    def difference(values):
        return np.linalg.eigvalsh(ham(values[left]))[0]-np.linalg.eigvalsh(ham(values[right]))[0]
    target=difference(v["empty"])
    def loaded(f):
        return (1-f)*v["charged20"]+f*v["charged40"]
    lo,hi=0.,1.
    assert difference(loaded(lo))>target>difference(loaded(hi))
    for _ in range(32):
        mid=(hi+lo)/2
        if difference(loaded(mid))>target:
            lo=mid
        else:
            hi=mid
    frac=(hi+lo)/2
    data={}
    for tag,values in (("empty",v["empty"]),("compensated",loaded(frac))):
        spectrum=[]
        rails=[]
        for mask in (left,right):
            energies,states=np.linalg.eigh(ham(values[mask]))
            gap=energies[1]-energies[0]
            dipole=abs((states[:,1]*positions[mask])@states[:,0])
            rails.append({"E0_meV":float(energies[0]),"gap_meV":float(gap),
                          "frequency_THz":float(gap/cfg["h_meV_ps"]),"dipole_length_nm":float(dipole)})
            spectrum.extend(energies[:5])
        full=np.linalg.eigvalsh(ham(values))
        contrast=rails[1]["gap_meV"]-rails[0]["gap_meV"]
        data[tag]={"rails_left_right":rails,"gap_R_minus_L_meV":contrast,
                   "center_wall_max_lowest_four_shift_meV":float(max(abs(full[:4]-np.sort(spectrum)[:4]))),
                   "log_left_to_right_excited_ground_ratio":{str(k):contrast/k for k in cfg["bath_energy_meV"]}}
    return {"charge_compensation_mV":20+20*frac,"mass":mass,"wall_nm":wall,"step_nm":step,
            "spectroscopy":data}


def calculate(cfg,data):
    nominal=solve(cfg,data,cfg["nominal_effective_mass_ratio"],350,2.5)
    sensitivity=[]
    for mass in [*cfg["mass_sensitivity"],cfg["nominal_effective_mass_ratio"]]:
        for step in cfg["step_sizes_nm"]:
            for wall in cfg["domains_nm"]:
                row=solve(cfg,data,mass,wall,step)
                a=row["spectroscopy"]
                # Four independent line centers for an empty-vs-loaded difference of gaps.
                change=a["compensated"]["gap_R_minus_L_meV"]-a["empty"]["gap_R_minus_L_meV"]
                sensitivity.append({"mass":mass,"step_nm":step,"wall_nm":wall,"compensation_mV":row["charge_compensation_mV"],
                                    "difference_of_gap_asymmetries_meV":change,
                                    "clearance_four_line_halfwidths_meV":change-4*cfg["spectral_halfwidth_meV"]})
    assert min(row["clearance_four_line_halfwidths_meV"] for row in sensitivity)>0
    return {"nominal":nominal,"sensitivity":sensitivity}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    args=ap.parse_args()
    cfg=read("independent_inputs.json")
    if args.source_zip:
        source=extract(args.source_zip,cfg)
        if args.check:
            assert source==read(cfg["data"])
        else:
            (HERE/cfg["data"]).write_text(json.dumps(source,separators=(",",":"))+"\n",encoding="utf8")
    result=calculate(cfg,read(cfg["data"]))
    if args.check:
        assert equal(result,read("independent_results.json"))
        print("3804 transverse probe spectrum, energy matching and mesh checks reproduced")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
