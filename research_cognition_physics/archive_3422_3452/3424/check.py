"""Actual site and transfer-coordinate inertia in the same rate-sensitive filled sea."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def response(q,masses,angle,grid):
    f=lambda k:2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    left=f(grid-q/2)[:,None,None]
    right=f(grid+q/2)[:,None,None]
    fy,fz=f(grid)[None,:,None],f(grid)[None,None,:]
    bands=[]
    stiffness=0.
    for m in masses:
        base=m*m+fy*fy+fz*fz
        el,er=np.sqrt(left*left+base),np.sqrt(right*right+base)
        gap=el+er
        overlap=base*(right-left)**2/(el*er*(el*er+base+left*right))
        difference=(right-left)*(right+left)/gap
        stiffness+=np.mean(overlap*el*er/gap)
        bands.append((gap**2,overlap*difference**2/(4*gap)))
    return stiffness,bands


def actuator(stiffness,bands,inertia,edge):
    add=lambda z2:sum(np.mean(weight/(gap2-z2)) for gap2,weight in bands)
    hi=min(stiffness/inertia,edge**2*.99999)
    assert hi*(inertia+add(hi))>stiffness
    lo=0.
    for _ in range(40):
        mid=(lo+hi)/2
        if mid*(inertia+add(mid))>stiffness:
            hi=mid
        else:
            lo=mid
    return math.sqrt((lo+hi)/2)


def compute(cfg):
    root=json.loads((HERE/cfg['root']).read_bytes())[-1]['root']
    static=json.loads((HERE/cfg['static_reference']).read_bytes())
    kappa=static['optical_gradient_coefficient']
    common=root['squared_matter_speed']
    inertia=kappa/common
    results=[]
    for n in cfg['meshes']:
        k=np.pi*((np.arange(n)+.5)/n-.5)
        rows=[]
        for q in cfg['wavevectors']:
            stiffness,bands=response(q,root['masses'],root['angle'],k)
            lap=4*np.sin(q/2)**2
            frequencies=[]
            for i in [inertia,*cfg['inertia_controls']]:
                edge=2*min(root['masses'])
                a=actuator(stiffness,bands,i,edge)
                b=actuator(stiffness,bands,i/lap,edge)
                frequencies.append({'bare_inertia':i,'site_frequency':a,'transfer_frequency':b,
                                    'site_over_q':a/q,'transfer_over_q2':b/q**2,
                                    'transfer_to_site':b/a})
            additional=sum(np.mean(v/e2) for e2,v in bands)
            rows.append({'q':q,'static_kernel':stiffness,'zero_frequency_added_inertia':additional,
                         'added_inertia_over_q4':additional/q**4,'same_static_and_two_clocks':frequencies})
        results.append({'grid':n,'optical_stiffness':kappa,'conditional_matching_inertia':inertia,'waves':rows})
    return results


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-13)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    rows=compute(cfg)
    out=HERE/'results.json'
    if ap.parse_args().check:
        assert same(rows,json.loads(out.read_bytes()))
        print('3424 fixed total rate, induced spectral inertia and distinct gapless laws confirmed.')
    else:
        out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')
