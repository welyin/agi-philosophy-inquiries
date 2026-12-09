"""Two equal-volume, bonded electrode films and the torque on all three layers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def geometry(R,x):
    gap2=3*R
    sum2=gap2/x
    return math.sqrt((sum2-gap2)/2),math.sqrt((sum2+gap2)/2)


def layer_limits(a,b,d):
    return np.array([math.sqrt(a*a-d),a,b,math.sqrt(b*b+d)])


def physical_sections(a,b,d,g):
    radii=layer_limits(a,b,d)
    J=np.pi*(radii[1:]**4-radii[:-1]**4)/2
    shear=np.array([g,1.,g])
    area=np.pi*(radii[1:]**2-radii[:-1]**2)
    return J,area,float(J@shear)


def ratios(R,x,w):
    x0=.6
    return math.atanh(x0)/math.atanh(x),x0/x*R*(R+w)/(1+w)


def ratio_limit(w):
    return (math.sqrt(w*w+4*(1+w)*math.atanh(.6)/.6)-w)/2


def radial_ritz(a,b,d,g,density_ratio,k,n):
    ends=layer_limits(a,b,d)
    points=np.concatenate([np.linspace(lo,hi,n,endpoint=False) for lo,hi in zip(ends,ends[1:])]+[ends[-1:]])
    K=np.zeros((3*n+1,3*n+1))
    mass=np.zeros_like(K)
    x,w=np.polynomial.legendre.leggauss(3)
    for i in range(3*n):
        lo,hi=points[i:i+2]
        dr=hi-lo
        r=lo+dr*(x+1)/2
        N=np.stack([(1-x)/2,(1+x)/2],axis=1)
        radial=w*dr/2*r**3
        shape=N.T@(radial[:,None]*N)
        grad=np.array([-1.,1.])/dr
        layer=i//n
        G=[g,1.,g][layer]
        rho=[density_ratio,1.,density_ratio][layer]
        sl=slice(i,i+2)
        K[sl,sl]+=G*(radial.sum()*np.outer(grad,grad)+k*k*shape)
        mass[sl,sl]+=rho*shape
    chol=np.linalg.cholesky(mass)
    right=np.linalg.solve(chol,K)
    transformed=np.linalg.solve(chol,right.T).T
    return math.sqrt(np.linalg.eigvalsh((transformed+transformed.T)/2)[0])/k


def calculate():
    R=1.2
    d=.10
    g=3.
    w=2*g*d/3
    low,high=.4,.6
    for _ in range(58):
        mid=(low+high)/2
        e,t=ratios(R,mid,w)
        if e*t>R*R:
            low=mid
        else:
            high=mid
    x=(low+high)/2
    e,t=ratios(R,x,w)
    a,b=geometry(R,x)
    j0,area0,k0=physical_sections(1.,2.,d,g)
    j1,area1,k1=physical_sections(a,b,d,g)
    assert math.isclose(t,k1/k0) and math.isclose(e,math.log(2)/math.log(b/a))
    assert np.allclose(area0[[0,2]],area1[[0,2]])
    assert math.isclose(math.log(t/R),math.log(R/e)) and 1<e<R<t<R*R
    between=1.078
    target=math.atanh(.6)/.6*(1+w)/(between*(between+w))
    lo,hi=.0001,3*between/(3*between+2*d)
    assert math.atanh(lo)/lo<target<math.atanh(hi)/hi
    for _ in range(52):
        trial=(lo+hi)/2
        if math.atanh(trial)/trial<target:
            lo=trial
        else:
            hi=trial
    shape=(lo+hi)/2
    em,mechanical=ratios(between,shape,w)
    assert math.isclose(em,mechanical)
    waves=[]
    for rho in (3.,6.):
        c0=math.sqrt(k0/(j0@np.array([rho,1.,rho])))
        for wave in (.3,1.,2.):
            coarse=radial_ritz(1.,2.,d,g,rho,wave,12)
            fine=radial_ritz(1.,2.,d,g,rho,wave,24)
            assert min(1,math.sqrt(g/rho))-1e-7<fine< c0+1e-7 and fine<=coarse+1e-7
            waves.append({'film_density_ratio':rho,'k_per_radius_unit':wave,
                          'longwave_speed':c0,'ritz_speed_12':coarse,'ritz_speed_24':fine})
    return {'initial_dielectric_radii':[1.,2.],'squared_radius_interval_per_film':d,
            'shear_ratio':g,'fixed_film_area_each':math.pi*d,'w':w,'R':R,
            'optimal_shape':x,'dielectric_radii_optimal':[a,b],
            'coated_electrical_and_torsional_ratios':[e,t],
            'whole_shaft_inertia_ratio_when_shear_speeds_aligned':t,
            'max_abs_log_error':math.log(t/R),'massless_electrode_log_bound':math.log(R),
            'common_multiplier_threshold_bare':ratio_limit(0.),
            'common_multiplier_threshold_film':ratio_limit(w),
            'common_example':{'R':between,'x':shape,'radii':list(geometry(between,shape)),
                              'electrical_and_mechanical_ratios':[em,mechanical]},
            'electrical_coordinate_reflection':(1-e)/(1+e),
            'twist_coordinate_reflection_matched_shear_speeds':(1-t)/(1+t),
            'dispersion_reference_section':waves}


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=2e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    results=calculate()
    path=HERE/'independent_results.json'
    if parser.parse_args().check:
        if not close(results,json.loads(path.read_text(encoding='utf8'))):
            raise SystemExit('3668 independent results mismatch')
        print('3668 independent check passed')
    else:
        path.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
