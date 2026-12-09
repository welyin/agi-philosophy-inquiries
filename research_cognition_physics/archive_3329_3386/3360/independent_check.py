"""Two quantized local links plus the AB,BA,LL,RR material shuttle at finite gap."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def vibronic(channel, h, size, inertia, v, U, pin):
    t=8.
    c=math.cos(h/4)
    k=2+c
    omega=math.sqrt((pin+k)/inertia)
    # Construct position operators on a larger space before compressing cosine and x^2.
    full=size+16
    lower=np.diag(np.sqrt(np.arange(1,full)),1)
    X=(lower+lower.T)/math.sqrt(2*inertia*omega)
    x,rot=np.linalg.eigh(X)
    def project(vec):
        return (rot[:size,:]*vec)@rot[:size,:].T
    def spring(d):
        if channel=='P':
            return project(2*t*((2+d)*(2+2*c)*(1-np.cos(x/8))+(1-d)*(1-np.cos(x/4))))
        return project(2*t*(4+2*d+2*(1-d)*c)*(1-np.cos(x/(4*math.sqrt(2)))))
    A,B=spring(1),spring(-1)
    bare=np.diag(omega*(np.arange(size)+.5))-k*project(x*x)/2
    S=np.diag([0.,0.,U,U])
    S[:2,2:]=-v
    S[2:,:2]=-v
    evals,ev=np.linalg.eigh(S)
    probs=abs(ev[:,0])**2
    # Each endpoint has its own calibrated harmonic support; centre held.
    pots=[(A,B),(B,A),(A+B,np.zeros_like(B)),(np.zeros_like(A),A+B)]
    def ground_energies(parity):
        a=np.arange(parity,size,2)
        b=np.arange(0,size,2)
        ident_a=np.eye(len(a));ident_b=np.eye(len(b))
        def vib(M,N):
            return np.kron((M+bare)[np.ix_(a,a)],ident_b)+np.kron(ident_a,(N+bare)[np.ix_(b,b)])
        dim=len(a)*len(b)
        H=np.kron(S,np.eye(dim))
        for j,(m,n) in enumerate(pots):
            sl=slice(j*dim,(j+1)*dim)
            H[sl,sl]+=vib(m,n)
        energies,states=np.linalg.eigh(H)
        # An odd x shake of the support is an actual readout operator.
        return energies[0], states[:,0].reshape(4,len(a),len(b)), np.linalg.eigvalsh(vib((A+B)/2,(A+B)/2))[0]
    e0,g,avg0=ground_energies(0)
    e1,e,avg1=ground_energies(1)
    idx0=np.arange(0,size,2);idx1=np.arange(1,size,2)
    X_odd=X[np.ix_(idx1,idx0)]
    dipole=float(abs(np.einsum('jai,ab,jbi->',e,X_odd,g)))
    assert dipole>.85/math.sqrt(2*inertia*omega)
    ell2=1/(2*inertia*omega)
    charge_modulation=(c-1)/2 if channel=='P' else 1-c
    second_order=0.
    for strength,gap in [(charge_modulation**2*(1-probs[2:].sum()),.1),
                         (k*k*probs[2:].sum(),10.)]:
        second_order-=strength*ell2**2*(1/gap+1/(gap+2*omega))
    assert abs(second_order/((e1-e0)-(avg1-avg0))-1)<.01
    return dict(second_order_shift=second_order,joint_gap=float(e1-e0),mean_potential_gap=float(avg1-avg0),
                classical_harmonic=omega,shuttle_displacement=float((e1-e0)-(avg1-avg0)),
                clock_gap=float(evals[1]-evals[0]),crowded_probability=float(probs[2:].sum()),
                drive_dipole=dipole)


def compute(n):
    rows=[]
    for frac in (0.,.5):
        h=math.pi*frac
        p,q=[vibronic(a,h,n,10000.,.5,9.9,.25) for a in ('P','Q')]
        rows.append(dict(h_over_pi=frac,P=p,Q=q,joint_signed_gap=p['joint_gap']-q['joint_gap'],
                         mean_signed_gap=p['mean_potential_gap']-q['mean_potential_gap'],
                         shuttle_signed_difference=p['shuttle_displacement']-q['shuttle_displacement']))
    return rows


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):check(x,y)
    else:np.testing.assert_allclose(a,b,rtol=5e-10,atol=3e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=compute(12)
    check(result,compute(16))
    path=Path(__file__).with_name('independent_results.json')
    if args.check: check(result,json.loads(path.read_text(encoding='utf8')))
    else:path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
