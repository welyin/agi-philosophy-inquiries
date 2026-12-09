"""Intrinsic simplicial hinge loaded by an exchanged, conserved cavity quantum."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def readout(a, k, g, n, rho, chords):
    flat = a*math.sqrt(8/3)
    upper = a*math.sqrt(3)
    force = lambda l: n*g/l**2-k*(l-flat)
    assert force(upper)<0
    if n:
        lo, hi = flat, upper
        for _ in range(56):
            mid = (lo+hi)/2
            if force(mid)>0:
                lo = mid
            else:
                hi = mid
        length = (lo+hi)/2
    else:
        length = flat
    radius = math.sqrt(a*a-length**2/4)
    phi = 2*math.asin(a/(2*radius))
    wedge_height = math.sqrt(radius**2-a*a/4)
    assert 0<rho<wedge_height
    bend = 2*math.pi-3*phi
    polygon = 6*chords*rho*math.sin(phi/(2*chords))
    field = n*g/length
    elastic = .5*k*(length-flat)**2
    released = n*g/flat-field-elastic
    assert abs(force(length))<2e-15 and released>=-2e-15
    return {"n":n,"hinge_length":length,"source_dumped":n*g/flat,
            "spring_energy":elastic,"cavity_energy":field,"work_recovered_or_heat":released,
            "cavity_line_relative_to_unloaded":flat/length,"section_wedge_angle":phi,
            "deficit_radians":bend,"three_chord_length":3*a*rho/radius,"polygon_length":polygon,"arc_circumference":3*phi*rho,
            "local_cross_section_radius_limit":wedge_height,
            "incremental_stiffness":k+2*n*g/length**3}


def compute(c):
    a, k, g = (c[i] for i in ("outer_length","spring_stiffness","quantum_energy_times_length"))
    rho, s = c["transverse_radius"], c["chords_per_wedge"]
    rows = [readout(a,k,g,n,rho,s) for n in c["occupations"]]
    base = rows[0]
    assert abs(base["deficit_radians"])<1e-13
    err = c["calibration_fraction"]
    # k,g enter the root only by the monotone ratio g/k.
    for row in rows:
        n = row["n"]
        trials = [readout(a,k*(1+dk),g*(1+dg),n,rho,s)
                  for dk,dg in itertools.product((-err,err),repeat=2)]
        for name in ("cavity_line_relative_to_unloaded","deficit_radians","polygon_length"):
            row[name+"_interval"]=[min(t[name] for t in trials),max(t[name] for t in trials)]
        row["polygon_time_ratio_to_empty_at_fixed_face_speed"]=row["polygon_length"]/base["polygon_length"]
    assert rows[1]["deficit_radians_interval"][0]>rows[2]["deficit_radians_interval"][1]
    flat = base["hinge_length"]
    threshold = k*(math.sqrt(3)*a-flat)*(3*a*a)/g
    slope = -9*math.sqrt(2)*g/(k*flat**2*a)
    increment = 1e-6
    small_load = readout(a,k,g,increment,rho,s)
    assert abs((small_load["deficit_radians"]-base["deficit_radians"])/increment-slope)<5e-6
    return {"observations":rows,"excluded_degeneracy_occupation_threshold":threshold,
            "linear_response_per_added_quantum_at_zero":slope,
            "number_conserving_resonant_transfer_pulse_area":math.pi/2}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert near(data,json.loads(path.read_bytes()))
        print("3431 exchanged load, intrinsic angle, polygon timing and work ledger verified.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
