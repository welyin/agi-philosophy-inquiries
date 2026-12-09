"""Retarded four-edge kernel and finite-time work for the filled 27-color ring."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
E=np.eye(4)
W=np.vstack([E,E,-E,-E,[E[i]+E[j] for i,j in itertools.combinations(range(4),2)],np.zeros((5,4))])
ROOT=np.array([1,-1,0,0]); OTHER=np.array([2,-1,-1,0])
Y=np.array([1,1,-1,-1])/2; Z=np.array([0,0,1,-1])/math.sqrt(2)
P=np.array([0,1,-1,0])/math.sqrt(2); Q=np.array([1,1,1,-3])/math.sqrt(12)


def matrices(phases):
    h=np.zeros((4,4),complex)
    first=[]; second=[]
    for i,angle in enumerate(phases):
        j=(i+1)%4
        directed=np.zeros_like(h)
        directed[j,i]=-np.exp(1j*angle)
        h+=directed+directed.conjugate().T
        first.append(1j*(directed-directed.conjugate().T))
        second.append(-(directed+directed.conjugate().T))
    return h, np.array(first), np.array(second)


def kernel(phi,w):
    h,j,d=matrices(np.full(4,phi/4))
    e,v=np.linalg.eigh(h)
    amplitudes=np.array([v[:,0].conj()@op@v[:,1:] for op in j])
    gap=e[1:]-e[0]
    residue=amplitudes[:,None,:]*amplitudes.conj()[None,:,:]
    response=np.sum(residue/(w-gap)-residue.conj()/(w+gap),axis=2)
    diag=np.diag([np.vdot(v[:,0],op@v[:,0]) for op in d])
    return diag+response


def sum_kernel(direction,h,p,q,w):
    result=np.zeros((4,4),complex)
    for level in np.unique(W@direction):
        sector=W[(W@direction)==level]
        result+=(sector@p)@(sector@q)*kernel(h*level,w)
    return result


def unitary(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def pulse(direction,h,p,amplitude,pattern=(1,0,0,0)):
    # Change edge 0 for a finite interval; read the force on unpulsed edge 1.
    work=current=0.
    for weight in W:
        charge=weight@p
        phi=h*(weight@direction)
        before=np.full(4,phi/4)
        hop,vertex,_=matrices(before)
        after=before+amplitude*charge*np.asarray(pattern)
        changed=matrices(after)[0]
        e,v=np.linalg.eigh(hop)
        start=v[:,0]
        switchback=unitary(changed,.85)@start
        work+=float(np.vdot(switchback,hop@switchback).real-e[0])
        final=unitary(hop,.60)@switchback
        current+=charge*float((np.vdot(final,vertex[1]@final)-np.vdot(start,vertex[1]@start)).real)
    return {'net_switch_work':work,'edge_1_current_change':current}


def physical_link_pulse(p,amplitude):
    h=math.pi/3
    target=pulse(ROOT,h,p,amplitude)
    adjacent=pulse(ROOT,h,p,-amplitude)['net_switch_work']
    flat_pair=sum(pulse(ROOT,0,p,sign*amplitude)['net_switch_work'] for sign in (1,-1))
    mixed=pulse(ROOT,0,p,amplitude,(1,0,-1,0))['net_switch_work']
    target.update({'two_xz_faces_work':flat_pair,'second_xy_face_work':adjacent,
                   'one_xV_face_work':mixed,
                   'all_touched_faces_work':target['net_switch_work']+adjacent+flat_pair+mixed})
    return target


def components(z):
    return {'real':float(z.real),'imag':float(z.imag)}


def run():
    h=math.pi/6
    yz=np.array([Y,Z]).T
    group=[]
    for charge in (-1,0,1):
        group_weights=W[W@ROOT==charge]
        projections=group_weights@yz
        group.append({'signed_root_charge':charge,'states':len(projections),
                      'YZ_Gram':(projections.T@projections).tolist()})
    rows=[]
    for omega in (0.,.67+.015j,1.70+.015j,2.12+.015j,3.31+.015j):
        a=sum_kernel(ROOT,h,Y,Y,omega); b=sum_kernel(ROOT,h,Z,Z,omega)
        cross=sum_kernel(ROOT,h,Y,Z,omega)
        assert max(abs(a-b).ravel())<5e-13 and max(abs(cross).ravel())<1e-13
        assert max(abs(a-a.T).ravel())<5e-13
        rows.append({'omega':components(omega),'common_edge_1_0':components(a[1,0]),
                     'max_color_kernel_difference':float(max(abs(a-b).ravel())),
                     'max_nonreciprocity':float(max(abs(a-a.T).ravel()))})
    g=np.array([1,0,-1,0])
    w=1e-3
    k0=sum_kernel(ROOT,h,Y,Y,0.)
    k1=sum_kernel(ROOT,h,Y,Y,w)
    mass=float((g@(k0-k1)@g/w**2).real)
    mass_formula=1+math.cos(h/4)/(2*math.cos(h/2))
    assert abs(mass-mass_formula)<1e-6
    frequency=2.12+.015j
    single=kernel(h,frequency)
    assert abs(single[0,1]-single[1,0])>.01
    shifted=[]
    for label,p in [('P',P),('Q',Q)]:
        k=sum_kernel(OTHER,h,p,p,1.70+.015j)
        shifted.append({'polarization':label,'edge_1_0':components(k[1,0])})
    pulses=[]
    for a in (.05,.25,.65,1.):
        r={'amplitude':a,'Y':physical_link_pulse(Y,a),'Z':physical_link_pulse(Z,a)}
        r['Y_minus_Z_current']=r['Y']['edge_1_current_change']-r['Z']['edge_1_current_change']
        r['Y_minus_Z_work']=r['Y']['net_switch_work']-r['Z']['net_switch_work']
        r['Y_minus_Z_work_all_faces']=r['Y']['all_touched_faces_work']-r['Z']['all_touched_faces_work']
        pulses.append(r)
    assert abs(pulses[-1]['Y_minus_Z_current'])>1e-4
    assert abs(pulses[-1]['Y_minus_Z_work'])>1e-4
    return {'t':1,'signed_groups':group,'h_for_kernels':h,'retarded_kernels':rows,
            'single_charged_sector_nonreciprocity':components(single[0,1]-single[1,0]),
            'two_edge_pure_gauge_low_frequency_mass':mass,'exact_mass':mass_formula,
            'bare_plus_three_faces_I':1e8+3+mass_formula,
            'second_source_kernel_at_1p70_plus_i0p015':shifted,
            'pulse_h':math.pi/3,'pulse_duration':.85,'delay':.60,'finite_pulses':pulses}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=2e-8,rel_tol=2e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    path=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(path.read_text(encoding='utf-8')))
        print('3347 retarded kernel and finite-work checks passed')
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
