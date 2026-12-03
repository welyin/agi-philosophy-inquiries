"""Agreement of finite-window stress integrals and independently weighted particle receipts."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


OUT = Path(__file__).resolve().with_name("independent_results.json")
MOMENTUM, ENERGY = F(4,3), F(5,3)


def momentum(axis, sign):
    components = [F(0)]*3
    components[axis] = sign*MOMENTUM
    return components


def position(center, p, t):
    return [x+v*t/ENERGY for x,v in zip(center,p)]


def moment(x, p, origin):
    return sum((x[i]-origin[i])*p[i] for i in (0,1))/2


def inside(x):
    return all(abs(y)<1 for y in x)


def end_inventory(center, out_axis, t, origin):
    axis = 0 if t < 0 else out_axis
    v = energy = F(0)
    total_p = [F(0)]*3
    for sign in (-1,1):
        p = momentum(axis,sign)
        x = position(center,p,t)
        assert all(abs(component)!=1 for component in x)
        if inside(x):
            v += moment(x,p,origin)
            energy += ENERGY
            total_p = [a+b for a,b in zip(total_p,p)]
    return v,energy,total_p


def window(center, out_axis, start, end, origin=(F(0),F(0))):
    interior = F(0)
    face = [F(0)]*3
    net_energy = F(0)
    net_momentum = [F(0)]*3
    for axis,seg_start,seg_end in ((0,F(-4),F(0)),(out_axis,F(0),F(4))):
        for sign in (-1,1):
            p = momentum(axis,sign)
            hits = sorted((bound-center[axis])*ENERGY/p[axis] for bound in (-1,1))
            length = max(F(0), min(end,seg_end,hits[1])-max(start,seg_start,hits[0]))
            interior += length*(p[0]**2+p[1]**2)/(2*ENERGY)
            # Crossing list comes from face locations, not energy or endpoint change.
            for time in hits:
                if seg_start < time < seg_end and start < time < end:
                    x = position(center,p,time)
                    assert abs(x[axis])==1 and all(abs(e)<1 for i,e in enumerate(x) if i!=axis)
                    outward = 1 if p[axis]*x[axis]>0 else -1
                    face[axis] += outward*moment(x,p,origin)
                    net_energy += outward*ENERGY
                    net_momentum = [a+outward*b for a,b in zip(net_momentum,p)]
    v0,e0,p0 = end_inventory(center,out_axis,start,origin)
    v1,e1,p1 = end_inventory(center,out_axis,end,origin)
    assert interior == v1-v0+sum(face)
    assert e1-e0+net_energy==0
    assert all(b-a+f==0 for a,b,f in zip(p0,p1,net_momentum))
    return dict(pressure_area=str(interior),endpoint_moment_change=str(v1-v0),
                face_weighted_momentum=[str(e) for e in face],
                net_outward_energy=str(net_energy),net_outward_momentum=[str(e) for e in net_momentum])


def calculate():
    c = (F(0),)*3
    cases = {}
    for name,axis in [('turned',2),('forward',0)]:
        for label,lo,hi in [('inside',F(-1),F(1)),('all',F(-2),F(2))]:
            cases[f'{name}_{label}'] = window(c,axis,lo,hi)
    assert cases['turned_inside']['pressure_area']=='16/15'
    assert cases['forward_inside']['pressure_area']=='32/15'
    assert cases['turned_all']['pressure_area']=='4/3'
    assert cases['forward_all']['pressure_area']=='8/3'
    offset=(F(1,4),F(1,6),F(0))
    a=window(offset,2,F(-11,10),F(-7,10))
    b=window(offset,2,F(-11,10),F(-7,10),(F(1,7),F(-2,5)))
    assert a['pressure_area']==b['pressure_area'] and a['endpoint_moment_change']!=b['endpoint_moment_change']
    # Stationary continuum holdout: side length two, p=1+cos(z)/4 on z in [0, pi/2].
    step=math.pi/(2*4096)
    interior=4*sum((1+math.cos((i+.5)*step)/4)*step for i in range(4096))
    per_side_pair=math.pi+.5
    assert abs(interior-2*per_side_pair)<1.e-8
    eps_r=eps_p=F(1,100)
    four_record_error=4*(eps_r*MOMENTUM+F(3,2)*eps_p+eps_r*eps_p)/2
    assert 2*four_record_error < F(16,15)
    return dict(round=2665, c=1, particle_mass=1, momentum=str(MOMENTUM),energy=str(ENERGY),
                windows=cases, shifted_origin=[a,b],
                steady_holdout=dict(volume_quadrature=round(interior,8),
                                    x_face_pair=round(per_side_pair,8),y_face_pair=round(per_side_pair,8),
                                    axial_face_pair=0,above_uniform_baseline=1),
                four_receipts_error_bound=str(four_record_error),
                minimum_separation_for_inside_pair=str(F(16,15)-2*four_record_error))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    payload=json.dumps(result,indent=2)+"\n"
    if args.check:
        if json.loads(OUT.read_text(encoding='utf-8'))!=result:
            raise SystemExit('stored independent output differs')
    else:
        OUT.write_text(payload,encoding='utf-8')
    print('2665 independent PASS',hashlib.sha256(payload.encode()).hexdigest()[:12])
