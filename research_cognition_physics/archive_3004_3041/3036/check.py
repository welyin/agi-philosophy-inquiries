"""Three-ion driven crystal: infer the trap from COM alone, predict relative frequencies."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def characteristic(beta,q,shell):
    indexes=np.arange(-shell,shell+1)
    diagonal=(beta+2*indexes)**2
    off=q*np.ones(2*shell)
    return np.linalg.eigvalsh(np.diag(diagonal)+np.diag(off,1)+np.diag(off,-1))[0]


def infer(com,drive,shell=5):
    bx,by,bz=2*np.array(com)/drive
    def dc_sum(q):
        return characteristic(bx,q,shell)+characteristic(by,q,shell)+bz*bz
    lo,hi=0.,.4
    assert dc_sum(lo)>0>dc_sum(hi)
    for _ in range(48):
        mid=(lo+hi)/2
        if dc_sum(mid)>0:
            lo=mid
        else:
            hi=mid
    q=(lo+hi)/2
    return bz*bz,characteristic(by,q,shell),q


def static_shape(az,ky):
    distance=(3*az/ky)**(1/3)
    z=(az/(4*(az-ky/3)))**(1/3)
    return np.array([z,math.sqrt(distance*distance-z*z)/3])


def stiffness(z,u,az,ky):
    """Orthonormal relative coordinates, (odd z,even y) followed by (even z,odd y)."""
    r2=z*z+9*u*u
    strength=az/r2**1.5
    zz=strength*(3*z*z/r2-1)
    yy=strength*(27*u*u/r2-1)
    mix=strength*math.sqrt(3)*9*z*u/r2
    far=az/(2*z)**3
    return np.array([[[az+zz+4*far,mix],[mix,ky+3*yy]],
                     [[az+3*zz,mix],[mix,ky+yy-2*far]]])


def integrate(state,duration,steps,coeff,with_modes):
    az,ay,q=coeff
    def derivative(t,s):
        z,u=s[:2]
        ky=ay-2*q*math.cos(2*t)
        coupling=az/(z*z+9*u*u)**1.5
        accel=[-az*z+coupling*z+az/(4*z*z), -ky*u+3*coupling*u]
        result=np.empty_like(s)
        result[:4]=[*s[2:4],*accel]
        if with_modes:
            blocks=s[4:].reshape(2,4,4)
            db=result[4:].reshape(2,4,4)
            db[:,:2]=blocks[:,2:]
            db[:,2:]=-stiffness(z,u,az,ky)@blocks[:,:2]
        return result
    h=duration/steps
    for i in range(steps):
        t=i*h
        k1=derivative(t,state)
        k2=derivative(t+h/2,state+h*k1/2)
        k3=derivative(t+h/2,state+h*k2/2)
        k4=derivative(t+h,state+h*k3)
        state=state+(h/6)*(k1+2*k2+2*k3+k4)
    return state


def solve(com,drive,steps):
    az,ay,q=infer(com,drive)
    ky=(2*com[1]/drive)**2
    base=static_shape(az,ky)
    static_frequencies=np.sqrt(np.sort(np.linalg.eigvalsh(stiffness(*base,az,ky)).ravel()))*drive/2
    def shoot(x):
        return integrate(np.r_[x,0.,0.],math.pi/2,steps//2,(az,ay,q),False)[2:4]
    x=base*np.array([1,1-q/2])
    eps=1e-6
    for _ in range(12):
        v=shoot(x)
        if np.linalg.norm(v)<2e-14:
            break
        jac=np.column_stack([(shoot(x+eps*e)-shoot(x-eps*e))/(2*eps) for e in np.eye(2)])
        x=x-np.linalg.solve(jac,v)
    assert np.linalg.norm(shoot(x))<1e-12 and min(x)>0
    start=np.r_[x,0.,0.,np.tile(np.eye(4),(2,1,1)).ravel()]
    end=integrate(start,math.pi,steps,(az,ay,q),True)
    residual=max(abs(end[:4]-start[:4]))
    assert residual<1e-7
    modes=[]
    for block in end[4:].reshape(2,4,4):
        multipliers=np.linalg.eigvals(block)
        assert max(abs(abs(multipliers)-1))<2e-7
        angles=np.angle(multipliers)
        assert sum(angles>0)==2
        modes.extend(angles[angles>0]*drive/(2*math.pi))
    return {'q_radial':q,'dc_y':ay,'dc_z':az,'coordinates_initial':x.tolist(),
            'static_relative_kHz':static_frequencies.tolist(),
            'driven_relative_kHz':sorted(modes),'orbit_closure':residual}


def infer_transverse(x, z, lower, drive, steps, model, interval):
    """Locate one candidate in the specified sign-changing aspect-ratio interval."""
    name=model+'_relative_kHz'
    def predict(y):
        if model == 'static':
            az,ky=(2*z/drive)**2,(2*y/drive)**2
            vals=np.linalg.eigvalsh(stiffness(*static_shape(az,ky),az,ky)).ravel()
            return np.sqrt(np.sort(vals))*drive/2
        return solve((x,y,z),drive,steps)[name]
    left,right=np.array(interval)*z
    f_left=predict(left)[0]-lower
    f_right=predict(right)[0]-lower
    assert f_left*f_right<0
    for _ in range(25):
        if abs(f_right)<1e-7: break
        proposal=right-f_right*(right-left)/(f_right-f_left)
        if not interval[0]*z<proposal<interval[1]*z:
            proposal=(right+left)/2
        left,f_left=right,f_right
        right=proposal
        vals=predict(right)
        f_right=vals[0]-lower
    assert abs(f_right)<1e-7 and interval[0]*z<right<interval[1]*z
    return [right,float(predict(right)[1])]


def compute(c):
    data=np.array(list(c['secular_kHz'].values()))
    drive=c['drive_kHz']
    coarse, fine=[solve(data[:,0],drive,n) for n in c['floquet_steps']]
    np.testing.assert_allclose(coarse['driven_relative_kHz'],fine['driven_relative_kHz'],atol=.003,rtol=0)
    np.testing.assert_allclose(infer(data[:,0],drive,5),infer(data[:,0],drive,8),atol=1e-12,rtol=0)
    corners=[solve(data[:,0]+np.array(sign)*data[:,1],drive,c['floquet_steps'][0])
             for sign in itertools.product((-1,1),repeat=3)]
    result={'nominal':fine,'mesh_max_kHz':float(np.max(abs(np.subtract(
              fine['driven_relative_kHz'],coarse['driven_relative_kHz']))))}
    for key in ('static_relative_kHz','driven_relative_kHz'):
        a=np.array([v[key] for v in corners])
        result[key+'_sampled_corner_boxes']=np.stack((a.min(0),a.max(0)),axis=1).tolist()
    measured=np.array(list(c['held_out_kHz'].values()))[:,0]
    for typ in ('static','driven'):
        result[typ+'_nominal_minus_observed_kHz']=(np.array(fine[typ+'_relative_kHz'][:2])-measured).tolist()
        low,width=c['held_out_kHz']['lower']
        candidates=[]
        for interval in c['inversion_aspect_brackets']:
            trace=infer_transverse(data[0,0],data[2,0],low,drive,c['floquet_steps'][-1],typ,interval)
            corners=[infer_transverse(data[0,0]+sx*data[0,1],data[2,0]+sz*data[2,1],
                                     low+sl*width,drive,c['floquet_steps'][0],typ,interval)
                     for sx,sz,sl in itertools.product((-1,1),repeat=3)]
            candidates.append({'predicted_y_and_upper_kHz':trace,'aspect_bracket':interval,
                'sampled_corner_boxes':np.stack((np.min(corners,axis=0),np.max(corners,axis=0)),axis=1).tolist()})
        result[typ+'_from_lower_line']=candidates
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for l,r in zip(a,b): compare(l,r)
    else:
        np.testing.assert_allclose(a,b,atol=2e-6,rtol=1e-9)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--write',action='store_true')
    group.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=compute(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'results.json'
    if args.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        compare(result,json.loads(path.read_bytes()))
        print('3036 three COM frequencies, periodic orbit, four relative modes reproduced.')
