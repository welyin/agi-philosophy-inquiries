"""Retarded transfer between calibrated population ports of freely moving triangular stars."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
STEPS=np.array([[1,0],[0,1],[-1,1],[-1,0],[0,-1],[1,-1]])
ANGLE=np.arange(6)*math.pi/3
NORMAL=np.stack([np.cos(ANGLE),np.sin(ANGLE)],axis=1)


def build(c,n):
    s=c['spacing']
    m=c['mass_per_copy']
    delta=c['detuning']
    g=math.sqrt(math.e)*s*math.exp(-s*s/2)
    gp=g*(1/s-s)
    gpp=g*(s*s-3)
    hop=math.sqrt(math.e)*math.exp(-4*s*s)
    h=np.diag([0.]+[delta]*6)
    h[0,1:]=h[1:,0]=g
    e,v=np.linalg.eigh(h)
    w=e[1:]-e[0]
    gs=v[:,0]
    ex=v[:,1:]
    bond=ex[0,:,None]*gs[None,1:]+ex[1:,:].T*gs[0]
    conv=np.sqrt(2*w)
    j=gp*conv[:,None]*bond
    weights=np.array([np.ones(6),np.cos(2*ANGLE),np.sin(2*ANGLE)])
    ports=np.zeros((3,8))
    ports[:,2:]=(weights@(gs[1:,None]*ex[1:,:]))*conv
    d2=hop*(64*s*s-8)+2*gs[0]*gs[1]*gpp
    first=-8*s*hop+2*gs[0]*gs[1]*gp
    assert abs(first)<1e-12
    k=2*math.pi*np.arange(n)/n
    k1,k2=np.meshgrid(k,k,indexing='ij')
    phase=k1[:,:,None]*STEPS[:,0]+k2[:,:,None]*STEPS[:,1]
    stretch=np.expm1(1j*phase)[:,:,:,None]*NORMAL[None,None,:,:]/math.sqrt(m)
    kmat=np.zeros((n,n,8,8),dtype=complex)
    kmat[:,:,:2,:2]=d2*np.einsum('...ja,...jb->...ab',stretch.conj(),stretch)
    mix=np.einsum('ej,...ja->...ea',j,stretch)
    kmat[:,:,2:,:2]=mix
    kmat[:,:,:2,2:]=mix.conj().swapaxes(-1,-2)
    kmat[:,:,2:,2:]=np.diag(w**2)
    ev,vec=np.linalg.eigh(kmat)
    assert ev.min()>-1e-12 and np.max(abs(ev[0,0,:2]))<1e-12
    proj=np.einsum('...im,ai->...am',vec.conj(),ports)
    # Independently recover the six-arm static Hessian (B is an all-ones matrix multiplier).
    schur=d2*np.eye(6)-j.T@(j/w[:,None]**2)
    diag_minus_off=schur[0,0]-schur[0,1]
    off=schur[0,1]
    np.testing.assert_allclose(schur,diag_minus_off*np.eye(6)+off,atol=1e-12)
    return dict(n=n,k1=k1,k2=k2,w=np.sqrt(np.maximum(ev,0)),vec=vec,ports=ports,
                proj=proj,clamped_bond=d2, relaxed_A=diag_minus_off,relaxed_B=off,
                detector_variance=float(np.dot(gs[1:]**2,weights[1]**2)-np.dot(gs[1:]**2,weights[1])**2))


def kernel(data,source,target,r):
    phase=np.exp(1j*(r[0]*data['k1']+r[1]*data['k2']))[:,:,None]
    proj=data['proj']
    return phase*proj[:,:,target,:].conj()*proj[:,:,source,:]


def trans(data,source,target,r,t,width):
    w=data['w']
    pair=kernel(data,source,target,r)
    filt=np.sinc(w*width/(2*math.pi))
    disp=np.sum(pair*(t*np.sinc(w*t/math.pi))*filt)/data['n']**2
    work=np.sum(pair*np.cos(w*t)*filt**2)/data['n']**2
    assert max(abs(disp.imag),abs(work.imag))<1e-12
    return float(disp.real),float(work.real)


def incident_work(data,i,width):
    weight=abs(data['proj'][:,:,i,:])**2
    filt=np.sinc(data['w']*width/(2*math.pi))
    return float(np.sum(weight*filt**2)/(2*data['n']**2))


def early(data,r):
    coeff=kernel(data,0,1,r)
    return [float((np.sum(coeff*(data['w']**(2*j)))/data['n']**2).real*
                  (-1)**j/math.factorial(2*j+1)) for j in range(5)]


def run(c,n):
    d=build(c,n)
    width=c['pulse_width']
    rows=[]
    for r in c['positions']:
        for t in c['read_times']:
            displacement,work=trans(d,0,1,r,t,width)
            back,back_work=trans(d,1,0,[-r[0],-r[1]],t,width)
            np.testing.assert_allclose([displacement,work],[back,back_work],atol=2e-13)
            rows.append([r,t,displacement,work])
    i_a=incident_work(d,0,width)
    i_b=incident_work(d,1,width)
    t=c['direction_time']
    r=c['direction_radius']
    x=trans(d,0,1,[r,0],t,width)[0]
    x_odd=trans(d,0,2,[r,0],t,width)[0]
    rot=[trans(d,0,j,[0,r],t,width)[0] for j in [1,2]]
    np.testing.assert_allclose([x_odd,*rot],[0,-x/2,math.sqrt(3)*x/2],atol=1e-13)
    lead=[early(d,r) for r in ([1,0],[2,0],[3,0],[4,0])]
    for idx,row in enumerate(lead):
        assert np.max(abs(np.array(row[:max(2,idx+1)])))<1e-12
    assert abs(lead[1][2])>1e-7
    impulse=c['small_impulse_example']
    read_shift=impulse*x
    shot_budget=d['detector_variance']/read_shift**2
    return dict(clamped_bond=d['clamped_bond'],relaxed_A=d['relaxed_A'],relaxed_B=d['relaxed_B'],
                width=width,one_pulse_absorbed_per_squared_impulse=[i_a,i_b],
                rows_position_delay_read_cross_work=rows, direction_response=[x,x_odd,*rot],
                early_coeffs_by_distance_1_through_4=lead,
                maximum_normal_frequency=float(d['w'].max()),
                single_star_read_shift=read_shift,single_star_variance=d['detector_variance'],
                repetitions_for_one_noise_width_with_known_baseline=shot_budget)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-12),(a,b)


def calculate(c):
    small=run(c,c['size_check'])
    large=run(c,c['size'])
    residual=max(abs(i[j]-k[j]) for i,k in zip(small['rows_position_delay_read_cross_work'],
        large['rows_position_delay_read_cross_work']) for j in [2,3])
    return dict(size=c['size'],size_check=c['size_check'],box_difference=residual,**large)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=calculate(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    output=HERE/'results.json'
    if args.check:
        compare(result,json.loads(output.read_text(encoding='utf8')))
        print('3582 delayed population transfer OK')
    else:
        output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
