"""Exterior gas pressure through an actual shared face; backreaction on the hinge."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def volume(length,a):
    radial = math.sqrt(a*a-length*length/4)
    xy = math.sqrt(radial*radial-a*a/4)
    v = np.array([[0.,0.,-.5*length],[0.,0.,.5*length],[xy,-a/2,0.],[xy,a/2,0.]])
    single = abs(float(np.linalg.det(v[1:]-v[0])))/6
    closed = a*length*math.sqrt(3*a*a-length*length)/4
    assert abs(3*single-closed)<3e-14
    return 3*single


def solve(a, spring, g, flat, outside, n, thermal):
    lo,hi=math.sqrt(1.5)*a,math.sqrt(3)*a
    for _ in range(53):
        x=(lo+hi)/2
        grad_v=a*(3*a*a-2*x*x)/(4*math.sqrt(3*a*a-x*x))
        force=spring*(x-flat)-n*g/x**2-thermal*grad_v/(outside+volume(x,a))
        if force>0:
            hi=x
        else:
            lo=x
    return (hi+lo)/2


def compute(cfg):
    a=cfg["outer_length"]
    spring=cfg["spring_stiffness"]
    g=cfg["quantum_energy_times_length"]
    flat=a*math.sqrt(8/3)
    outside=volume(flat,a)
    thermal=.003
    data=[]
    for n in (0,1,2):
        empty_gas_length=solve(a,spring,g,flat,outside,n,0.)
        loaded=solve(a,spring,g,flat,outside,n,thermal)
        cap=volume(loaded,a)
        data.append({"n":n,"massless_probe_volume":volume(empty_gas_length,a),
                     "gas_loaded_length":loaded,"interior_volume":cap,
                     "pressure":thermal/(outside+cap),"tagged_gas_exterior_probability":outside/(outside+cap)})
    ref=data[0]
    for row in data:
        length=row["gas_loaded_length"]
        init=ref["gas_loaded_length"]
        n=row["n"]
        source=n*g/init
        change_cavity=n*g/length
        change_spring=.5*spring*((length-flat)**2-(init-flat)**2)
        thermal_heat=thermal*math.log((outside+row["interior_volume"])/(outside+ref["interior_volume"]))
        row.update({"open_exterior_pressure_ratio":row["pressure"]/ref["pressure"],
                    "isolated_exterior_pressure_ratio":1.,
                    "source_at_initial_clamp":source,"change_in_cavity":change_cavity,
                    "change_in_spring":change_spring,"isothermal_heat_to_gas":thermal_heat,
                    "reversible_work_out":source-change_cavity-change_spring+thermal_heat})
        assert row["reversible_work_out"]>=-2e-15
    return {"gas_N_kT":thermal,"rigid_exterior_volume":outside,"observations":data}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE.parent/"3431/inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert near(data,json.loads(path.read_bytes()))
        print("3436 independent tetrahedral volumes, exterior gas and mechanical work checked.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
