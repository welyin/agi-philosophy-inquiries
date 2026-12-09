"""Coherent axial and face-diagonal rulers coupled to the paired sea's local clock."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def network():
    axes=np.eye(3)
    rods=list(axes)
    for a,b in itertools.combinations(axes,2):
        rods.extend((a+b,a-b))
    return np.array(rods)


def mode(q, springs, direction):
    bonds=network()
    lens=np.linalg.norm(bonds,axis=1)
    unit=bonds/lens[:,None]
    angles=(bonds@direction)*q/2
    half=2*np.sin(angles)
    mat=half[:,None]*unit
    # Displacement is i times this real vector for the Fourier convention exp(i q.x).
    # Strain from u=i v is -mat@v, natural strain is -y.
    y=lens*np.cos(angles)
    w=np.sqrt(springs)
    v=np.linalg.lstsq(w[:,None]*mat,w*y,rcond=None)[0]
    remaining=y-mat@v
    extra=np.dot(springs*remaining,remaining)
    assert np.linalg.norm(mat.T@(springs*remaining))<1e-11
    return extra, -mat@v/lens, remaining


def compute(config):
    paired=json.loads((HERE/config["paired_sea"]).read_text(encoding="utf8"))["rows"]
    r=next(row for row in paired if row["mesh"]==56 and row["coupling_ratio"]==1.01)
    spring=config["spring"]
    springs=np.full(9,spring)
    mu=spring
    bulk=5*spring/3
    mass2=12*bulk*mu/(bulk+4*mu/3)
    rows=[]
    for old in r["modes"]:
        q=2*np.pi/old["wavelength"]
        row=dict(period=old["wavelength"],free_clock_rate=old["rate_per_relative_pair_exchange"])
        added, extension,_=mode(q,springs,np.array([1.,0.,0.]))
        src=-old["effective_energy_source"]
        clock=src/(old["relaxed_clock_kernel"]+added)
        row.update(spring_clock_kernel=added, loaded_clock_rate=clock,
                   axial_strain_per_exchange=extension[0]*clock,
                   transverse_strain_per_exchange=extension[1]*clock,
                   clock_fraction=clock/row["free_clock_rate"])
        assert added>=6*spring*(1-1e-12) and extension[1]==0 and extension[2]==0
        rows.append(row)
    directions=[]
    for v in ([1.,0.,0.],[1.,1.,0.],[1.,1.,1.]):
        axis=np.array(v)/np.linalg.norm(v)
        near,ex,_=mode(.001,springs,axis)
        finite,ex2,_=mode(2*np.pi/16,springs,axis)
        assert abs(near/mass2-1)<2e-7
        directions.append(dict(direction=v,small_q_kernel=near,period16_kernel=finite,
                               axis_extension_per_clock=ex2[:3].tolist()))
    # All positions of a deformed finite cubic cell stay in Euclidean space:
    # any triangle with shared vertices is isometrically developed by its Cartesian differences.
    return dict(bulk_modulus=bulk,shear_modulus=mu,nonzero_long_wave_load=mass2,
                leading_screening_length=math.sqrt(r["gradient"]/mass2),
                rows=rows,directions=directions)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-12)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if check:
        assert matches(data,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
