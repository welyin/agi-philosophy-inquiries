"""Transverse vacuum response to a scalar tilt of every original material band."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def hopping(k, theta):
    return 2*(np.cos(theta)*np.sin(k)-np.sin(theta)*np.sin(3*k))


def weight(grid, mat):
    theta = mat['angle']
    f = hopping(grid,theta)
    deriv = 2*(np.cos(theta)*np.cos(grid)-3*np.sin(theta)*np.cos(3*grid))
    xx,yy,zz = np.ix_(f*f,f*f,f*f)
    gy = deriv[None,:,None]**2
    out = np.zeros_like(grid)
    for mass in mat['masses']:
        square = mass*mass + xx+yy+zz
        out += np.mean(gy*(1-yy/square)/(4*square**1.5),axis=(1,2))
    return out


def finite_roots(grid, q, mat, speed):
    theta=mat['angle']
    c,s=math.cos(theta),math.sin(theta)
    f=hopping(grid,theta)
    fp=2*(c*np.cos(grid)-3*s*np.cos(3*grid))
    fpp=2*(-c*np.sin(grid)+9*s*np.sin(3*grid))
    xlo=hopping(grid-q/2,theta)[:,None,None]
    xhi=hopping(grid+q/2,theta)[:,None,None]
    fy,fz=f[None,:,None],f[None,None,:]
    tilt=(speed*np.cos(2*grid)*math.sin(q))[:,None,None]
    constant=0.
    modes=[]
    for m in mat['masses']:
        el=np.sqrt(m*m+fy**2+fz**2+xlo**2)
        eh=np.sqrt(m*m+fy**2+fz**2+xhi**2)
        energy=np.sqrt(m*m+fy**2+fz**2+f[:,None,None]**2)
        gap=el+eh
        overlap=fp[None,:,None]**2*(1+(m*m+xlo*xhi-fy**2+fz**2)/(el*eh))
        contact=np.mean((-fpp*f)[None,:,None]/energy)
        static_bubble=overlap/gap
        constant+=contact-np.mean(static_bubble)
        modes.append((static_bubble,gap**2))
    def response(z):
        delta=(z-tilt)**2
        return constant-sum(np.mean(bubble*delta/(pair-delta)) for bubble,pair in modes)
    roots=[]
    for sign in [-1,1]:
        low,high=0.,.95*(2*min(mat['masses'])-np.max(abs(tilt)))
        assert response(0)>0>response(sign*high)
        for _ in range(41):
            mid=(low+high)/2
            if response(sign*mid)>0: low=mid
            else: high=mid
        roots.append(sign*(low+high)/2)
    return {'q':q,'signed_kernel_zeros':roots,'drift_from_two_lines':sum(roots)/(2*q),
            'half_splitting_over_q':(roots[1]-roots[0])/(2*q)}


def compute(cfg):
    mat=json.loads((HERE/cfg['material']).read_bytes())[-1]['root']
    speed=cfg['step_velocity']
    matter=mat['squared_matter_speed']
    rows=[]
    for size in cfg['meshes']:
        k=np.pi*((np.arange(size)+.5)/size-.5)
        weights=weight(k,mat)
        eps=weights.mean()
        assert abs(eps-mat['electric'])<1e-8
        w=weights/eps
        mean=lambda x:np.mean(w*x)
        c2,c4=np.cos(2*k),np.cos(4*k)
        first=mean(c2)
        variance=mean((c2-first)**2)
        bound=1/(np.mean(1/w)-1)
        # Illustrate that matching both drifts requires unusual derivative extrema;
        # the full band's occupations must separately be checked for this profile.
        beta=(1-first)/(mean(c4)-first)
        corrected=c2+beta*(c4-c2)
        assert abs(mean(corrected)-1)<1e-13 and mean((corrected-1)**2)>=bound
        safe_speed=min(speed,.9*min(mat['masses'])/(abs(1-beta)/2+abs(beta)/4))
        width=math.sqrt(matter-speed**2*variance)
        entry={'mesh':size,'electric':eps,'first_moment':first,'one_hop_variance':variance,
               'predicted_material_drift':speed,'predicted_transverse_drift':speed*first,
               'field_endpoints':[speed*first-width,speed*first+width],
               'periodic_mean_matched_variance_lower_bound':bound,
               'two_harmonic_beta':beta,'certified_subcritical_two_harmonic_speed':safe_speed,
               'two_harmonic_variance':mean((corrected-1)**2),
               'two_harmonic_width_squared_loss':safe_speed**2*mean((corrected-1)**2)}
        if size==cfg['meshes'][-1]:
            entry['finite_waves']=[finite_roots(k,q,mat,speed) for q in cfg['wavevectors']]
        rows.append(entry)
    return rows


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=2e-10)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    result=compute(cfg)
    dest=HERE/'results.json'
    if ap.parse_args().check:
        assert near(result,json.loads(dest.read_bytes()))
        print('3428 transverse drift, variance obstruction and finite waves verified.')
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
