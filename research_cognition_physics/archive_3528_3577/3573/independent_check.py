"""Full fermion wedge at a calibrated trimer and a moving fourth labelled node."""
import json
import math
from pathlib import Path
import sys
import numpy as np


T = math.exp(15/32)
L = 96
C = 13/80
DELTA = 1.


def overlap(fields, norm):
    aa = np.sum(fields['f'][1:]*fields['f'][:-1])
    bb = np.sum(fields['p'][1:]*fields['p'][:-1])
    ff = np.sum(fields['f']**2)
    pp = np.sum(fields['p']**2)
    wing=(aa*ff+C*C*(bb*ff+aa*pp))/norm
    center=(aa*aa+2*C*C*aa*bb)/norm
    return wing,center


def vector(pos):
    rr=np.sum(pos*pos,axis=1)
    return pos*np.where(rr<=36,np.exp((1-rr)/2),0.)[:,None]


def trial():
    x,y=np.meshgrid(np.arange(-20,21),np.arange(-20,21),indexing='ij')
    z=x*x+y*y
    coords=np.stack([x,y],axis=-1)
    f=np.rint(10000*np.exp(-z/(32*1.55**2)))/10000
    g=np.rint(10000*np.exp(-z/(32*.95**2)))/10000
    p=coords*g[:,:,None]
    ff,pp=np.sum(f*f),np.sum(p*p)
    norm=ff*ff+2*C*C*ff*pp
    wing,center=overlap({'f':f,'p':p},norm)
    xy=coords.reshape(-1,2)/4
    f=f.ravel()
    p=p.reshape(-1,2)
    v=vector(xy)
    potential=-4*C*ff*np.sum(f*np.sum(p*v,axis=1))/norm
    p_occ=2*C*C*ff*pp/norm
    e0=T*(12-8*wing-4*center)+potential+DELTA*p_occ
    k=2*math.pi/L
    e3=e0+2*T*(1-math.cos(k))*center
    free=2*T*(1-math.cos(k))
    return xy,f,p,norm,dict(zero_momentum_trimer=e0,
                moving_trimer=e3, free_opposite_momentum_A=free,
                sum_before_contact=e3+free, trimer_p_fraction=p_occ)


def readout(z,xy,f,p,norm,duration):
    w=vector(xy-np.asarray(z)/4)
    p=-C*p
    w2=np.sum(w*w,axis=1)
    p2=np.sum(p*p,axis=1)
    wp=np.sum(w*p,axis=1)
    area2=(w[:,0]*p[:,1]-w[:,1]*p[:,0])**2
    early=np.zeros(3)
    after=np.zeros(3)
    for i in range(len(xy)):
        c2=w2[i]+w2
        s_p=c2*f[i]**2*f**2
        same=area2[i]*f**2+area2*f[i]**2
        different=w2[i]*p2*f[i]**2+w2*p2[i]*f**2-2*wp[i]*wp*f[i]*f
        rows=np.array([s_p,same,different])
        gap=np.sqrt(DELTA**2+4*c2)
        pulse_weight=(2*np.sin(.5*duration*gap)/gap)**2
        early+=np.sum(rows,axis=1)/norm
        after+=np.sum(rows*pulse_weight,axis=1)/norm
    return dict(Z_in_grid_steps=z, early_coefficients=early.tolist(),
                probabilities_after_selective_pulse=after.tolist(),
                sum_probability=float(after.sum()), per_launch_joint=float(after.sum()/L**2))


def compute():
    xy,f,p,norm,pre=trial()
    rows=[readout(z,xy,f,p,norm,.75) for z in [(0,0),(4,0),(0,4),(8,0)]]
    assert pre['zero_momentum_trimer']<-.4 and pre['sum_before_contact']<-.34
    assert abs(rows[0]['early_coefficients'][1])<1e-18
    assert rows[1]['probabilities_after_selective_pulse'][1]>.001
    np.testing.assert_allclose(rows[1]['early_coefficients'],rows[2]['early_coefficients'],atol=1e-13)
    return dict(L=L,Kx=2*math.pi/L,t=T,delta=DELTA,pulse_time=.75,
                order=['old_s_and_p','two_p_on_same_wing','two_p_on_distinct_wings'],
                trial_energy=pre,readouts=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-12),(a,b)


if __name__=='__main__':
    dest=Path(__file__).with_name('independent_results.json')
    data=compute()
    if sys.argv[1:]==['--check']:
        compare(data,json.loads(dest.read_text(encoding='utf8')))
        print('3573 independent OK')
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    else:
        raise SystemExit('use --check or no argument')
