"""Continuous-band sign certificate and direct rational-flux half-filled spectra."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
PREV=runpy.run_path(str(HERE.parent/"../archive_3387_3421/3417"/"independent_check.py"))
I=PREV["I"]
SBOX,DBOX=PREV["SBOX"],PREV["DBOX"]
ROOT=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_text(encoding="utf-8"))[-1]["root"]
ANGLE=ROOT["angle"]
D=ROOT["internal_ratio"]
GOLD=PREV["GOLD"]


class FineGrid(PREV["Grid"]):
    """The certified one-axis strip gives exp(.12*320)-1 > 4e16."""
    def __init__(self):
        super().__init__(320)

    def integral(self,val,cap):
        return super().integral(val,cap*(2e13/4e16))


def magnetic_enclosure(grid):
    t=grid.t
    s=I(*SBOX)
    dial=I(*DBOX)
    one,three,four=map(I,[1.,3.,4.])
    c2=(one+s*s).reciprocal()
    b=one+-(s*(three+-(four*t)))
    x=four*t*b*b*c2
    q=one+-(three*s*(one+-(four*t)))
    g=four*(one+-t)*q*q*c2
    xx,yy,zz=[x.axis(j) for j in range(3)]
    total=I(0.)
    for m in PREV["OLD"]["masses_squared"]():
        u2=I(m.lo/PREV["OLD"]["SCALE"],m.hi/PREV["OLD"]["SCALE"])
        w=u2*dial*dial*(one+s)*(one+s)*c2 + xx+yy+zz
        iw=w.reciprocal()
        K=I(.25)*g.axis(0)*g.axis(1)*iw*w.sqrt().reciprocal()*(one+-(I(5.)*xx*yy*iw*iw))
        total+=grid.integral(K,4e7)
    return total


def certificate():
    grid=FineGrid()
    magnetic=magnetic_enclosure(grid)
    edges_s=np.linspace(*SBOX,7)
    edges_D=np.linspace(*DBOX,7)
    fd=[]
    for a,b in zip(edges_s,edges_s[1:]):
        for c,d in zip(edges_D,edges_D[1:]):
            fd.append(grid.response(I(a,b),I(c,d),{"FD"})["FD"])
    enclosure=I(min(x.lo for x in fd),max(x.hi for x in fd))
    correction=I(-.5)*I(*DBOX)*enclosure*magnetic.reciprocal()
    assert enclosure.hi<0 and correction.lo>.001
    return {"s":list(SBOX),"D":list(DBOX),"parameter_cells":len(fd),"k_nodes_per_axis":320,
            "flat_M":magnetic.as_list(),"fixed_angle_partial_D_F":enclosure.as_list(),
            "excess_light_log_speed_slope_over_matter":correction.as_list()}


def f(p):
    return 2*(np.cos(ANGLE)*np.sin(p)-np.sin(ANGLE)*np.sin(3*p))


def magnet(n,q,nz=64):
    B=2*np.pi/q
    p=2*np.pi*np.arange(q)/q
    x=f(p)**2
    xy0=x[:,None]+x[None,:]
    first=np.roll(np.eye(q),1,axis=1)
    third=np.roll(np.eye(q),3,axis=1)
    ky=(np.pi+B)*np.arange(q)
    h=np.diag(2*(np.cos(ANGLE)*np.cos(ky)+np.sin(ANGLE)*np.cos(3*ky)))
    h+=np.cos(ANGLE)*(first+first.T)+np.sin(ANGLE)*(third+third.T)
    xyb=np.linalg.eigvalsh(h)**2
    z=f(2*np.pi*np.arange(nz)/nz)**2
    masses=np.array(ROOT["masses"])/n
    def energy(xy):
        return -n*n*sum(np.sqrt(m*m+xy+zz).mean() for m in masses for zz in z)/nz
    e0,eb=energy(xy0),energy(xyb)
    return {"q_flux_denominator":q,"B":B,"filled_energy_difference_per_site":float(eb-e0),
            "twice_difference_over_B2":float(2*(eb-e0)/B**2)}


def electric(n,size=96):
    p=2*np.pi*np.arange(size)/size
    x,y,z=np.ix_(f(p)**2,f(p)**2,f(p)**2)
    vy2=(2*(np.cos(ANGLE)*np.cos(p)-3*np.sin(ANGLE)*np.cos(3*p)))**2
    total=0.
    for m in ROOT["masses"]:
        w=(m/n)**2+x+y+z
        total+=np.mean(vy2[None,:,None]*(1-y/w)/(4*w**1.5))/n**2
    return float(total)


def run():
    cert=certificate()
    rows=[]
    for n in (.8,1.,1.2):
        samples=[magnet(n,q) for q in (64,256,512)]
        M=(4*samples[-1]["twice_difference_over_B2"]-samples[-2]["twice_difference_over_B2"])/3
        eps=electric(n)
        v2=4*n**4*(np.cos(ANGLE)-3*np.sin(ANGLE))**2
        rows.append({"N":n,"lower_upper_rest_mass_frequency":sorted(n*m for m in ROOT["masses"]),
                     "magnetic_boxes":samples,"magnetic_field_extrapolation":M,"uniform_electric":eps,
                     "matter_squared_speed":v2,"gauge_squared_speed":M/eps,
                     "gauge_to_matter_squared_speed_ratio":M/(eps*v2)})
    assert rows[0]["gauge_to_matter_squared_speed_ratio"]<.998
    assert abs(rows[1]["gauge_to_matter_squared_speed_ratio"]-1)<1e-4
    assert rows[2]["gauge_to_matter_squared_speed_ratio"]>1.002
    return {"held_angle":ANGLE,"D":D,"bounded_continuum":cert,"finite_checks":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-9),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    options=cli.parse_args()
    out=run()
    file=HERE/"independent_results.json"
    if options.check:
        compare(out,json.loads(file.read_text(encoding="utf-8")))
        print("3426 independent --check passed")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
