"""Finite-angle curvature sum and two published potassium collision runs."""
import json
import math
from pathlib import Path
import sys

import numpy as np


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        assert math.isclose(a,b,abs_tol=3e-11,rel_tol=2e-12)


def mesh(scale):
    # A closed octahedron with actual corner angles and no boundary edges.
    vertices=np.vstack([np.eye(3),-np.eye(3)])*scale
    deficits=np.full(6,2*np.pi)
    area=0.
    for a in [0,3]:
        for b in [1,4]:
            for c in [2,5]:
                area+=np.linalg.norm(np.cross(vertices[b]-vertices[a],vertices[c]-vertices[a]))/2
                for i,j,k in [(a,b,c),(b,c,a),(c,a,b)]:
                    p,q=vertices[j]-vertices[i],vertices[k]-vertices[i]
                    deficits[i]-=math.atan2(np.linalg.norm(np.cross(p,q)),np.dot(p,q))
    assert abs(sum(deficits)-4*np.pi)<1e-13
    return dict(area=area, integrated_gaussian_curvature=sum(deficits))


def run():
    unit=1.66053907e-27
    atomic_mass=38.9637065*unit
    h=6.62607015e-34
    counts={}
    for label,relative in [('merged',2.3),('separated',3.5)]:
        freq=atomic_mass*(relative*1e-3)**2/(8*h)
        counts[label]=dict(relative_mm_s=relative,each_mm_s=relative/2,
                          kinetic_energy_per_atom_Hz=freq,
                          twenty_percent_velocity_sensitivity_Hz=[freq*.8**2,freq*1.2**2])
    # Scaled examples: tension=1, linear-curvature coefficient in Q=0.3.
    surface=4*math.pi*(2-2**(2/3))
    cases={}
    for kbar in [0.,.1]:
        values=[surface*r*r+.3*r+4*math.pi*kbar for r in [1.,2.,3.]]
        intercept=3*values[0]-3*values[1]+values[2]
        assert abs(intercept-4*math.pi*kbar)<3e-14
        cases[str(kbar)]=dict(release_excluding_kinetic=values, three_radii_intercept=intercept)
    return dict(potassium=counts, nominal_kinetic_energy_ratio=(3.5/2.3)**2,
                finite_mesh=[mesh([1,1,1]),mesh([1.4,.8,1/1.12])],
                example_three_radii=cases, capillary_equal_energy_scale_rel_speed_over_Romega2=
                math.sqrt(1.5*(2-2**(2/3))))


if __name__=='__main__':
    path=Path(__file__).with_name('independent_results.json')
    rows=run()
    if sys.argv[1:]==['--check']:
        verify(rows,json.loads(path.read_text(encoding='utf-8')))
        print('3562 independent OK')
    elif not sys.argv[1:]:
        path.write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
