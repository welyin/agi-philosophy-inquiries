"""Finite time with three freely hopping carriers and both paths kept coherently."""
import json
import math
from pathlib import Path
import sys

import numpy as np


HOP = math.exp(15/32)
DIRECTIONS = [(1,0),(-1,0),(0,1),(0,-1)]
STEPS = [(x,y,0,0) for x,y in DIRECTIONS]+[(0,0,x,y) for x,y in DIRECTIONS]+[
    (-x,-y,-x,-y) for x,y in DIRECTIONS]
START = (4,0,-4,0)
SWAPPED = (-4,0,4,0)


def neighborhood(order):
    basis=[START,SWAPPED]
    lookup={key:i for i,key in enumerate(basis)}
    layer=list(basis)
    for _ in range(order):
        later=[]
        for site in layer:
            for a,b,c,d in STEPS:
                key=(site[0]+a,site[1]+b,site[2]+c,site[3]+d)
                if key not in lookup:
                    lookup[key]=len(basis)
                    basis.append(key)
                    later.append(key)
        layer=later
    coord=np.array(basis)
    adjacency=np.array([[lookup.get(tuple(site+step),len(basis)) for site in coord]
                        for step in np.array(STEPS)],dtype=np.int32)
    return coord,adjacency


def vector(xy):
    r2=np.sum(xy*xy,axis=-1)
    return xy*np.where(r2<=36,np.exp((1-r2)/2),0.)[...,None]


def static(angle,overlap):
    square=2+2*overlap*math.cos(angle)
    return (1-math.sqrt(1+4*square))/2


def scenario(pos,adj,tag,order,times):
    first=vector(pos[:,:2]/4)
    second=vector(pos[:,2:]/4)
    v=np.column_stack([first,second]) if tag else first+second
    state=np.zeros((len(pos),v.shape[1]+1))
    state[:2,0]=1/math.sqrt(2)
    def apply(x):
        p=.5*x
        p[:,0]=- .5*x[:,0]+np.einsum('ij,ij->i',v,x[:,1:])
        p[:,1:]+=v*x[:,:1]
        pad=np.vstack([x,np.zeros((1,x.shape[1]))])
        for neighbors in adj:
            p-=HOP*pad[neighbors]
        return p
    evolved=[state.astype(complex) for _ in times]
    term=state
    first_power=None
    second_power=None
    for j in range(1,order+1):
        term=apply(term)/j
        if j==1:
            first_power=float(np.linalg.norm(term[:,1:])**2)
        if j==2:
            second_power=float(np.linalg.norm(term[:,1:])**2)
        for i,t in enumerate(times):
            evolved[i]+=(-1j*t)**j*term
    norm_bound=12*HOP+math.sqrt(.25+(2 if tag else 4))
    rows=[]
    for t,psi in zip(times,evolved):
        error=(norm_bound*t)**(order+1)/math.factorial(order+1)
        amp=np.linalg.norm(psi[:,1:])
        rows.append(dict(time=t,p_probability=float(amp**2),
                         norm_error_bound=error,
                         probability_interval=[max(0.,float(amp-error))**2,min(1.,float(amp+error))**2]))
    return dict(first_order_probability_coefficient=first_power,
                second_amplitude_square=second_power, rows=rows)


def compute():
    order=8
    times=[.025,.05,.075]
    pos,adj=neighborhood(order)
    tagged=scenario(pos,adj,True,order,times)
    common=scenario(pos,adj,False,order,times)
    assert abs(tagged['first_order_probability_coefficient']-2)<1e-12
    assert common['first_order_probability_coefficient']==0
    parts=[]
    for group in [STEPS[:4],STEPS[4:8],STEPS[8:]]:
        coords=(np.array(START)+np.array(group))/4
        v=vector(coords[:,:2])+vector(coords[:,2:])
        parts.append(float(HOP**2*np.sum(v*v)/4))
    assert abs(sum(parts)-common['second_amplitude_square'])<1e-12
    for a,b in zip(tagged['rows'],common['rows']):
        assert a['probability_interval'][0]>b['probability_interval'][1]
    return dict(t_center_or_wing=HOP, order=order, reached_relative_sites=len(pos),
                times_in_inverse_exchange_units=times,tagged=tagged,common=common,
                common_quartic_coefficient_wing_A_wing_B_center=parts,
                adiabatic_clamped_energy=[dict(angle_degrees=theta,tagged=static(math.radians(theta),0),
                    common=static(math.radians(theta),1)) for theta in [0,90,180]])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-13)


if __name__=='__main__':
    path=Path(__file__).with_name('independent_results.json')
    data=compute()
    if sys.argv[1:]==['--check']:
        compare(data,json.loads(path.read_text(encoding='utf-8')))
        print('3567 independent OK')
    elif not sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
