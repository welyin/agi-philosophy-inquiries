"""Finite-angle Maxwell amplitudes, rank at fixed spacelike transfer, and overlap readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRIC = np.diag([1.,-1.,-1.,-1.])
SLOTS = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]


def probe(energy, q, mass, angle, photon):
    k = math.sqrt(energy**2 - mass**2 - q*q/4)
    center = np.array([energy,k*math.cos(angle),k*math.sin(angle),0])
    transfer = np.array([0.,0.,0.,q])
    incoming, outgoing = center-transfer/2, center+transfer/2
    dot_prod = incoming @ METRIC @ outgoing
    assert abs(incoming @ METRIC @ incoming - mass**2) < 2e-15
    if photon:
        pol = np.array([0.,-math.sin(angle),math.cos(angle),0])
        fa = np.outer(incoming,pol)-np.outer(pol,incoming)
        fb = np.outer(outgoing,pol)-np.outer(pol,outgoing)
        field = -(fa@METRIC@fb.T+fb@METRIC@fa.T)
        field += .5*METRIC*np.sum(fa*(METRIC@fb@METRIC))
        split = (np.outer(incoming,outgoing)+np.outer(outgoing,incoming)
                 - q*q*np.outer(pol,pol)-dot_prod*METRIC)
        assert np.allclose(field,split)
    else:
        field = (np.outer(incoming,outgoing)+np.outer(outgoing,incoming)
                 -(dot_prod-mass**2)*METRIC)
    trace = np.sum(field*METRIC)
    assert abs(trace - (0 if photon else 2*mass**2-q*q)) < 2e-14
    assert np.max(abs(transfer @ METRIC @ field)) < 2e-14
    kernel = (field - .5*trace*METRIC)/(q*q)
    return np.array([kernel[i,j]*(1 if i==j else 2) for i,j in SLOTS])


def form_from_density(z):
    # s=2r/a has exponential probability exp(-s) ds.
    s=np.linspace(0.,40.,24001)
    values=np.exp(-s)*np.sinc(z*s/(4*np.pi))
    # Composite Simpson quadrature; truncated tail <= exp(-40).
    return (s[1]-s[0])*(values[0]+values[-1]+4*np.sum(values[1:-1:2])
                         +2*np.sum(values[2:-1:2]))/3


def compute():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    q,e,m=cfg['Q'],cfg['energy'],cfg['mass']
    count=cfg['photon_angles']
    angles=np.arange(count)*2*np.pi/count
    A=np.stack([probe(e,q,0,phi,True) for phi in angles])
    U=probe(e,q,m,cfg['massive_azimuth'],False)
    B=np.vstack([A,U])
    blind=np.array([1.,-1.,-1.,0.,0.,0.])
    assert np.linalg.matrix_rank(A)==5 and np.linalg.matrix_rank(B)==6
    assert np.max(abs(A@blind)) < 3e-14
    assert abs(U@(q*q*blind) + .5*(2*m*m-q*q)) < 1e-13
    src=np.asarray(cfg['source_covariant'])
    shifted=src+.4*q*q*blind
    y0,y1=B@src,B@shifted
    assert np.allclose(y0[:-1],y1[:-1])
    assert np.max(abs(np.linalg.solve(B,y1)-shifted))<1e-13
    blind_mass=q/math.sqrt(2)
    Bfail=np.vstack([A,probe(e,q,blind_mass,cfg['massive_azimuth'],False)])
    assert np.linalg.matrix_rank(Bfail,tol=1e-11)==5
    cross = []
    for mass in cfg['massless_comparison']:
        C=np.vstack([A,probe(e,q,mass,cfg['massive_azimuth'],False)])
        cross.append(dict(mass=mass, min_singular=float(np.linalg.svd(C,compute_uv=False)[-1])))
    mol=json.loads((HERE/cfg['molecule_spectrum']).read_bytes())
    a=mol['a_715_and_770_nm'][1]
    lengths=cfg['Q_times_a']
    base=math.atan(lengths[0]/4)/(lengths[0]/4)
    form=[]
    for z in lengths:
        g=math.atan(z/4)/(z/4)
        assert abs(g-form_from_density(z))<2e-11
        form.append(dict(Q_nm_inverse=z/a, Qa=z, constituent_after_calibration=g/base,
                         pair_after_calibration=1))
    return dict(photon_rank=5, joint_rank=6, photon_singular=np.linalg.svd(A,compute_uv=False).tolist(),
                joint_singular=np.linalg.svd(B,compute_uv=False).tolist(), initial=y0.tolist(),
                improved=y1.tolist(), improvement_contrast=float(y1[-1]-y0[-1]),
                blind_mass=blind_mass, conditioning_by_mass=cross, dimer_a_nm=a,
                molecular_normalized=form)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            verify(a,b)
    else:
        assert math.isclose(x,y,abs_tol=1e-11,rel_tol=1e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    path=HERE/'results.json'
    result=compute()
    if parser.parse_args().check:
        verify(result,json.loads(path.read_bytes()))
        print('3550 finite photon vertices, joint reconstruction and molecular overlap verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            out.write(json.dumps(result,indent=2)+'\n')
