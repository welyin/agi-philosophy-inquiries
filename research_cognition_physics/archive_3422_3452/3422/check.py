"""Static force from spatially nonuniform clock rates in a common filled quantum sample."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def evaluate(cfg,size):
    pars=json.loads((HERE/cfg['matched_material']).read_bytes())[-1]['root']
    c,s = np.cos(pars['angle']), np.sin(pars['angle'])
    k=np.pi*((np.arange(size)+.5)/size-.5)
    def f(k):
        return 2*(c*np.sin(k)-s*np.sin(3*k))
    fx,fy,fz=np.ix_(f(k),f(k),f(k))
    v=2*(c*np.cos(k)-3*s*np.cos(3*k))[:,None,None]
    contact=optical=quartic=0.
    for m in pars['masses']:
        base=m*m+fy*fy+fz*fz
        w=base+fx*fx
        e=np.sqrt(w)
        inter=v*v*base/w
        optical+=np.mean(inter/e)
        fsecond=-2*(c*np.sin(k)-9*s*np.sin(3*k))[:,None,None]
        contact+=np.mean(-fx*fsecond/e)
        quartic-=np.mean(inter*(fx*v/e)**2/(32*e**3))
    assert abs(contact-optical) < 2e-8
    waves=[]
    for q in cfg['dimensionless_wavevectors']:
        low=f(k-q/2)[:,None,None]
        high=f(k+q/2)[:,None,None]
        kg=ka=sum_moment=transition_weight=0.
        for m in pars['masses']:
            base=m*m+fy*fy+fz*fz
            el=np.sqrt(base+low*low)
            eh=np.sqrt(base+high*high)
            # Half-filled signed partners and the two Fourier coefficients of the cosine.
            overlap=.25*base*(high-low)**2/(el*eh*(el*eh+base+low*high))
            gap=el+eh
            energy_change=(high-low)*(high+low)/gap
            kg+=np.mean(overlap*2*el*eh/gap)
            ka-=np.mean(overlap*energy_change**2/(2*gap))
            sum_moment+=np.mean(overlap*gap/2)
            transition_weight+=np.mean(overlap*energy_change**2/4)
        assert kg>0>ka and abs(kg-ka-sum_moment)<2e-15
        waves.append({'q':q,'static_curvature_geometric':kg,'static_curvature_arithmetic':ka,
                      'geometric_over_q2':kg/q**2,'arithmetic_over_q4':ka/q**4,
                      'energy_weighted_density_sum_over_two':sum_moment,
                      'total_linear_modulation_transition_weight':transition_weight})
    bulk=[{'rate':n,'matter_rest_energies':[n*m for m in pars['masses']],
           'common_squared_speed':n*n*pars['squared_matter_speed'],
           'induced_electric':pars['electric']/n,'induced_magnetic':n*pars['magnetic']}
           for n in cfg['bulk_rate_factors']]
    return {'mesh':size,'uniform_samples':bulk,'optical_sum':optical,'bond_contact':contact,
            'leading_geometric_over_q2':optical/8,'leading_arithmetic_over_q4':quartic,
            'finite_q':waves}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-13)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    data=[evaluate(cfg,n) for n in cfg['meshes']]
    out=HERE/'results.json'
    if cli.parse_args().check:
        assert same(data,json.loads(out.read_bytes()))
        print('3422 clamped rate profiles, curvature and independent optical sum verified.')
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
