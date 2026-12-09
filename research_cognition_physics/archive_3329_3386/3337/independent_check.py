"""Covariant two-time work tomography for two moving finite BFSS matrix blocks."""
import argparse
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SOURCES=[(.5,.72,.27,(.17,-.08,.11),3.1,(1.,0.,0.)),
         (1.,-.48,.19,(-.09,.12,.03),-2.4,(0.,1.,0.))]
OFFSET,EPS,FAR=1.7,.13,16.


def spin_matrices(j):
    ms=np.arange(j,-j-1,-1)
    plus=np.diag([sqrt(j*(j+1)-m*(m+1)) for m in ms[1:]],1)
    return np.array([(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(ms)])


def radial(q0,slope,time):
    # Local analytic solution of q''=-2q^3 without a time stepper.
    a=[q0,slope]
    for n in range(26):
        cube=sum(a[i]*a[j]*a[n-i-j] for i in range(n+1) for j in range(n-i+1))
        a.append(-2*cube/((n+1)*(n+2)))
    return float(np.polynomial.polynomial.polyval(time,a))


def color_rotation(J, rate, direction, time):
    A0=rate*np.einsum('i,ijk->jk',direction,J)
    eig,basis=np.linalg.eigh(A0)
    return (basis*np.exp(1j*time*eig))@basis.conj().T, A0


def potential_energy(coords):
    return sum(np.linalg.norm(a@b-b@a,'fro')**2/2 for a,b in itertools.combinations(coords,2))


def signed_works(xs,i,v):
    # +/- offsets on one spatial axis; link in an otherwise empty spatial axis.
    n=len(v)
    y=np.zeros((n+1,n+1),complex)
    y[:n,n],y[n,:n]=EPS*v,EPS*v.conj()
    work=[]
    for shift in (-OFFSET,OFFSET):
        coords=[np.pad(x,((0,1),(0,1))) for x in xs]
        coords[i][n,n]=shift
        work.append(potential_energy(coords+[y])-potential_energy(coords))
    return work


def measured_position(xs,i,v):
    minus,plus=signed_works(xs,i,v)
    return (minus-plus)/(4*OFFSET*EPS**2)


def tomography(xs, reference):
    n=xs.shape[1]
    eye=np.eye(n,dtype=complex)
    mats=[]
    for i in range(3):
        def read(v):
            return measured_position(xs,i,reference@v)
        out=np.diag(np.array([read(e) for e in eye],dtype=complex))
        for j,k in itertools.combinations(range(n),2):
            base=(out[j,j]+out[k,k])/2
            re=read((eye[j]+eye[k])/sqrt(2))-base
            im=base-read((eye[j]+1j*eye[k])/sqrt(2))
            out[j,k],out[k,j]=re+1j*im,re-1j*im
        mats.append(out)
    return np.array(mats)


def fields(source,h,mode):
    j,q0,speed,drift,rate,axis=source
    J=spin_matrices(j)
    eye=np.eye(J.shape[1])
    drift=np.asarray(drift)[:,None,None]*eye
    def read(time):
        X=radial(q0,speed,time)*J+time*drift
        U,_=color_rotation(J,rate,axis,time)
        if mode=='original':
            return tomography(X,eye)
        return tomography(U@X@U.conj().T,U if mode=='transported' else eye)
    if h:
        E=(read(h)-read(-h))/(2*h)
        X0=read(0.)
    else:
        X0=q0*J
        E=speed*J+drift
        if mode=='naive':
            _,A0=color_rotation(J,rate,axis,0.)
            E=E+1j*(A0@X0-X0@A0)
    B=1j*np.array([X0[k]@X0[l]-X0[l]@X0[k] for k,l in ((1,2),(2,0),(0,1))])
    gauss=sum(x@e-e@x for x,e in zip(X0,E))
    return E,B,float(np.linalg.norm(gauss,'fro'))


def sym4(a,b,c,d):
    # Cyclic trace symmetry fixes the first insertion and leaves six orders.
    return sum(np.trace(a@x@y@z).real for x,y,z in itertools.permutations([b,c,d]))/6


def tensor(ea,ba,eb,bb):
    ia=np.eye(ea.shape[1]); ib=np.eye(eb.shape[1])
    def rel(a,b):
        return [np.kron(x,ib)-np.kron(ia,y.T) for x,y in zip(a,b)]
    E,B=rel(ea,eb),rel(ba,bb)
    pure_e=pure_b=norm_cross=dot_cross=0.
    for i,j in itertools.product(range(3), repeat=2):
        pure_e+=24*sym4(E[i],E[i],E[j],E[j])
        pure_b+=24*sym4(B[i],B[i],B[j],B[j])
        norm_cross-=48*sym4(E[i],E[i],B[j],B[j])
        dot_cross+=96*sym4(E[i],B[i],E[j],B[j])
    total=pure_e+pure_b+norm_cross+dot_cross
    return {'E4':pure_e,'B4':pure_b,'minus_48_E_squared_B_squared':norm_cross,
            'plus_96_E_dot_B_squared':dot_cross,'signed_mixed_sum':norm_cross+dot_cross,
            'STr_F4_polynomial':total,'potential_at_b16':-5*total/(128*FAR**7)}


def run():
    rows=[]
    for h in (0.,.2,.1,.05):
        row={'half_window':h}
        for mode in ('original','naive','transported'):
            a=fields(SOURCES[0],h,mode); b=fields(SOURCES[1],h,mode)
            row[mode]=dict(tensor(a[0],a[1],b[0],b[1]),gauss_norm_each=[a[2],b[2]])
        for key in ('E4','B4','signed_mixed_sum','STr_F4_polynomial'):
            assert abs(row['original'][key]-row['transported'][key])<1e-9
        rows.append(row)
    genuine=rows[0]['original']; fake=rows[0]['naive']
    assert genuine['signed_mixed_sum'] > 0 > fake['signed_mixed_sum']
    assert min(fake['gauss_norm_each'])> .5
    j,q,p,u,w,axis=SOURCES[0]
    J=spin_matrices(j)
    v=np.array([1.,0.])
    port={}
    for label in ('naive','transported'):
        records=[]
        for time in (-.05,.05):
            X=radial(q,p,time)*J+time*np.array(u)[:,None,None]*np.eye(2)
            U,_=color_rotation(J,w,axis,time)
            col=U@v if label=='transported' else v
            minus,plus=signed_works(U@X@U.conj().T,1,col)
            records.append({'time':time,'minus_offset_work':minus,'plus_offset_work':plus,
                            'signed_position':(minus-plus)/(4*OFFSET*EPS**2)})
        port[label]={'records':records,'centered_speed':(records[1]['signed_position']-records[0]['signed_position'])/.1}
    return {'source_parameters':SOURCES,'bridge_displacement':EPS,'signed_offset':OFFSET,
            'R':1.,'far_separation':FAR,'read_columns_per_axis_each':[4,9], 'windows':rows,
            'source_A_axis_2_spin_up_h005_single_port':port,
            'max_abs_individual_work_error_for_speed_error_001_at_h005':2*OFFSET*EPS**2*.05*.01}


def encode(value):
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(f'{value:.11g}')
    return value


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-10,rtol=1e-9))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    path=HERE/'independent_results.json'
    result=encode(run())
    if args.check:
        if not close(result,json.loads(path.read_text(encoding='utf-8'))):
            raise SystemExit('3337 independent check differs')
        print('3337 covariant work and signed one-loop contractions verified')
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
