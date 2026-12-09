"""Full static kernel of the filled material, plus a neutral point-to-point energy transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def kernel(n, root, nodes, tmax):
    k=2*np.pi*np.arange(n)/n
    a=root['angle']
    f=2*(np.cos(a)*np.sin(k)-np.sin(a)*np.sin(3*k))
    fv=np.ix_(f,f,f)
    base=sum(fi**2 for fi in fv)
    volume=n**3
    out=np.zeros_like(base)
    t,w=np.polynomial.legendre.leggauss(nodes)
    def corr(x):
        return np.fft.ifftn(abs(np.fft.fftn(x))**2).real/volume
    for m in root['masses']:
        e=np.sqrt(base+m*m)
        for t0,weight in zip((1+t)*tmax/2,w*tmax/2):
            h=np.exp(-t0*e)
            xcorr=corr(h*fv[0])
            out+=weight*(corr(e*h)-m*m*corr(h)-xcorr-xcorr.transpose(1,0,2)-xcorr.transpose(2,1,0))
    assert abs(out.flat[0]) < 1e-13
    out.flat[0]=0.
    assert out.flat[1:].min()>0
    for q in [(1,0,0),(0,2,3),(n//2,n//2,0)]:
        direct=0.
        for m in root['masses']:
            e=np.sqrt(m*m+base)
            ep=np.roll(e,q,axis=(0,1,2))
            dot=m*m+sum(fi*np.roll(fi,q[i],axis=i) for i,fi in enumerate(fv))
            direct+=np.mean((e*ep-dot)/(e+ep))
        assert abs(out[q]-direct) < 5e-12
    return out


def response(n,cfg,root,opt):
    k=kernel(n,root,cfg['integration_nodes'],cfg['integration_end'])
    rho=np.zeros_like(k)
    source=(0,0,0)
    sink=(n//2,0,0)
    rho[source]=cfg['energy_transfer']
    rho[sink]=-rho[source]
    rhat=np.fft.fftn(rho)
    nhat=np.zeros_like(rhat)
    nhat.flat[1:]=-rhat.flat[1:]/k.flat[1:]
    clock=np.fft.ifftn(nhat).real
    assert abs(clock.sum())<1e-14
    assert np.max(abs(np.fft.ifftn(k*nhat).real+rho))<1e-15
    stored=.5*np.vdot(nhat,k*nhat).real/n**3
    label=np.sum(rho*clock)
    assert stored>0 and abs(label+2*stored)<1e-15
    # A continuum coefficient fixed by optical work; no source readouts enter.
    lap=np.array(4*np.sin(np.pi*np.arange(n)/n)**2)
    lap=sum(np.ix_(lap,lap,lap))
    predicted=np.zeros_like(nhat)
    predicted.flat[1:]=-rhat.flat[1:]/(opt*lap.flat[1:])
    local=np.fft.ifftn(predicted).real
    watch=tuple(cfg['off_axis_readout'])
    return {'L':n,'minimum_nonzero_kernel':min(k.flat[1:]),'first_mode_over_q2':k[1,0,0]/(2*np.pi/n)**2,
            'clock_rate_increment_source':clock[source], 'clock_rate_increment_sink':clock[sink],
            'material_energy_stored':stored,'label_energy_change_during_relaxation':label,
            'delta_ground_energy':stored+label,'detector_xyz':list(watch),
            'detector_phase_minus_uniform':clock[watch]*cfg['read_time'],
            'gradient_only_periodic_prediction':local[watch]*cfg['read_time'],
            'measured_profile_along_x':[clock[j,0,0] for j in range(n//2+1)]}


if __name__=='__main__':
    from math import isclose
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    root=json.loads((HERE/cfg['material']).read_bytes())[-1]['root']
    opt=json.loads((HERE/cfg['optical']).read_bytes())[-1]['optical_sum']/4
    result={'optical_gradient_coefficient':opt,'linear_response':[response(n,cfg,root,opt) for n in cfg['boxes']]}
    path=HERE/'results.json'
    def same(a,b):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,list):
            return len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
        return isclose(a,b,rel_tol=4e-7,abs_tol=1e-14)
    if ap.parse_args().check:
        assert same(result,json.loads(path.read_bytes()))
        print('3423 positive full kernel, point source balance and remote time readout verified.')
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
