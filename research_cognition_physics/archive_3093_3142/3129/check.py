"""Ordered tensor bremsstrahlung, transverse Ward budget and four-wave readout."""
import argparse
import json
import math
from pathlib import Path

DIR = Path(__file__).resolve().parent


def dot(p,v):
    return p[0]*v[0]-sum(a*b for a,b in zip(p[1:],v[1:]))


def pole_weight(legs, direction, first_axis, second_axis):
    unit_soft = [1.,*direction]
    return sum(sign*coupling*(p[first_axis]**2-p[second_axis]**2)/dot(p,unit_soft)
               for sign,coupling,p in legs)


def event(K, mass, E):
    z = math.sqrt(E*E-mass*mass)
    Eout = E-K/2
    x = math.sqrt(Eout**2-mass*mass-(K/2)**2)
    incoming = [[E,0.,0.,z],[E,0.,0.,-z]]
    outgoing = [[Eout,x,-K/2,0.],[Eout,-x,-K/2,0.]]
    graviton = [K,0.,K,0.]
    for j in range(4):
        assert abs(sum(p[j] for p in incoming)-sum(p[j] for p in outgoing)-graviton[j]) < 1e-12
    assert all(abs(dot(p,p)-mass*mass)<1e-12 for p in incoming+outgoing)
    assert abs(dot(graviton,graviton))<1e-13
    return incoming,outgoing,graviton,x


def solve(inputs):
    kin = inputs['kinematics']
    assert kin['mass_A']==kin['mass_B']
    m, E = kin['mass_A'],kin['incoming_energy_each']
    inc,out,_,_ = event(0.,m,E)
    legs = [(-1,1.,p) for p in inc]+[(1,1.,p) for p in out]
    born_coefficient = pole_weight(legs,[0.,1.,0.],1,3)
    assert math.isclose(born_coefficient,4*(E**2-m*m)/E)
    results=[]
    for K in kin['first_graviton_energy']:
        inc,out,h,px = event(K,m,E)
        matter_legs = [(-1,1.,p) for p in inc]+[(1,1.,p) for p in out]
        matter = pole_weight(matter_legs,[0.,0.,1.],1,2)
        with_tensor = pole_weight(matter_legs+[(1,1.,h)],[0.,0.,1.],1,2)
        assert abs(with_tensor-matter+K)<1e-12
        # First x row and second y row of the gauge contraction. Nominal toy
        # violations are diagnostic controls, not the physical candidate.
        ga,gb,gh = .98,1.03,1.12
        signed = [(-1,ga,inc[0]),(-1,gb,inc[1]),(1,ga,out[0]),(1,gb,out[1]),(1,gh,h)]
        transverse = [sum(sign*g*p[j] for sign,g,p in signed) for j in [1,2]]
        assert abs(transverse[0]-px*(ga-gb))<1e-12
        assert abs(transverse[1]-K*(gh-(ga+gb)/2))<1e-12
        tol=kin['transverse_Ward_total_tolerance_in_common_units']
        results.append(dict(first_quantum_energy=K, x_momentum=px,
                    physical_plus_at_common_coupling=with_tensor,
                    physical_plus_suppress_first_quantum_as_source=matter,
                    illustrative_bound_tensor_minus_mean=tol/K,
                    illustrative_bound_matter_A_minus_B=tol/px))
    ang=inputs['angular_holdout']
    relative_angle=(math.sin(math.radians(ang['other_scattering_angle_degrees']))/
                    math.sin(math.radians(ang['reference_scattering_angle_degrees'])))**2
    obs=inputs['observations']
    center,minus,plus=obs['GWTC5_memory_enhancement']
    return {'Born_first_plus_soft_coefficient':born_coefficient, 'events':results,
            'quartic_contact':{'relative_correction_second_angle_over_first':relative_angle,
                               'absolute_contact_at_double_CM_energy':ang['energy_multiplier']**8,
                               'relative_correction_at_double_CM_energy':ang['energy_multiplier']**6},
            'population_memory_interval_68_percent':[round(center-minus,2),round(center+plus,2)]}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    target=DIR/'results.json'
    result=solve(json.loads((DIR/'inputs.json').read_text(encoding='utf-8')))
    if args.check:
        assert json.loads(target.read_text(encoding='utf-8'))==result
        print('3129: nested hard tensor, recoil, independent transverse residuals and quartic holdout checked')
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')

