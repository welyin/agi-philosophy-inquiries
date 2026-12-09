"""Two independently normalized material Bragg readouts of the same exchange grating."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def projected_gap(m,d,f,theta,d1):
    pauli_x=np.array([[0.,1.],[1.,0.]])
    pauli_z=np.diag([1.,-1.])
    gm=np.kron(pauli_z,pauli_z)
    gf=np.kron(pauli_x,pauli_z)
    gd=np.kron(np.eye(2),pauli_x)
    base=m*gm+d*gd
    left=np.linalg.eigh(base+f*gf)[1][:,2:]
    right=np.linalg.eigh(base-f*gf)[1][:,2:]
    return np.linalg.svd(left.conj().T@(theta*base+d1*gd)@right,compute_uv=False)


def run(cfg):
    mat=json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    paired=json.loads((HERE/cfg["paired_clock"]).read_text(encoding="utf8"))["rows"]
    gcs={z["mesh"]:z["G_c"] for z in json.loads((HERE/cfg["pair_threshold"]).read_text(encoding="utf8"))["grids"]}
    # For the new integration grids, take the equal-pitch susceptibility directly.
    rows=[]
    angle=mat["angle"]
    for sea in paired:
        mesh=sea["mesh"]
        k=np.pi*((np.arange(mesh)+.5)/mesh-.5)
        f=2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
        xyz=sum(np.ix_(f*f,f*f,f*f))
        gc=1/sum(np.mean(1/np.sqrt(m*m+xyz)) for m in mat["masses"])
        if mesh in gcs:
            assert abs(gc-gcs[mesh])<2e-8
        g=gc*sea["coupling_ratio"]
        d=math.sqrt(sea["gap_squared"])
        probes=[]
        for mode in sea["modes"]:
            q=2*math.pi/mode["wavelength"]
            f=2*(math.cos(angle)*math.sin(q/2)-math.sin(angle)*math.sin(3*q/2))
            theta=mode["rate_per_relative_pair_exchange"]
            d1=(2*d/g-mode["mixed_clock_gap"]*theta)/mode["amplitude_stiffness"]
            fnext=2*(math.cos(angle)*math.sin(3*q/2)-math.sin(angle)*math.sin(9*q/2))
            sector_spacing=min(math.sqrt(m*m+d*d+fnext*fnext)-math.sqrt(m*m+d*d+f*f) for m in mat["masses"])
            norm_bound=abs(theta)*math.sqrt(max(mat["masses"])**2+d*d+4*(abs(math.cos(angle))+abs(math.sin(angle)))**2)+abs(d1)
            amplitude=min(cfg["example_amplitude"],.01*sector_spacing/norm_bound)
            readings=[]
            for m in mat["masses"]:
                M=math.hypot(m,d)
                E=math.hypot(f,M)
                gap=math.hypot(theta*M+d1*d/M,d1*m*f/(M*E))
                sv=projected_gap(m,d,f,theta,d1)
                assert np.max(abs(sv-gap))<1e-9
                readings.append(dict(mass=m,unmodulated_local_gap=M,crossing_energy=E,
                                     full_gap_per_source=gap,full_gap_for_example=gap*amplitude,
                                     clock_estimate=gap/M,clamped_amplitude_clock=theta))
            contrast=(readings[1]["clock_estimate"]-readings[0]["clock_estimate"])/theta
            probes.append(dict(period=mode["wavelength"],clock_mode=theta,
                               gap_mode_per_source=d1,selected_amplitude=amplitude,
                               nearest_axial_level_spacing=sector_spacing,readings=readings,
                               fractional_light_minus_heavy=contrast))
        assert 3.9 < probes[-2]["fractional_light_minus_heavy"]/probes[-1]["fractional_light_minus_heavy"] < 4.1
        rows.append(dict(mesh=mesh,g_over_gc=sea["coupling_ratio"],probes=probes))
    return dict(inputs="static source; paired sea at half filling; weak charge-balanced spectral probes",rows=rows)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-9)
    return a==b


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if check:
        assert matches(result,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for r in result["rows"][-2:]:
        print(r["g_over_gc"],[(v["period"],round(v["fractional_light_minus_heavy"],6),
                                [round(t["full_gap_per_source"],6) for t in v["readings"]]) for v in r["probes"]])
