"""Calibrate route-tag overlap by real emission, then predict closed-channel label exchange."""
import argparse
import hashlib
import json
from math import acos, ceil, log, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
GAP,HOP,STRENGTH = 2.5,1.,1.
D = 2


def v(x):
    return np.sqrt(x*(4-x))


def propagator(x,dist):
    if 0<x<4:
        return -1j*np.exp(1j*dist*acos(1-x/2))/v(x)
    q = -np.sign(x-2)*np.exp(-np.arccosh(abs(2-x)/2))
    return np.sign(x-2)*q**dist/np.sqrt(x*(x-4))


def exchange(x,overlap2):
    h0 = STRENGTH**2*propagator(x+GAP,0)
    hd = STRENGTH**2*propagator(x+GAP,D)
    a = (h0/v(x))**2
    z = overlap2*(hd/v(x))**2
    return 2*z/((1-a+z)**2+4*a)


def near_emission(x):
    alpha = STRENGTH**2/(v(x)*v(x+GAP))
    phase = np.exp(1j*D*np.arccos(1-x/2))
    near = (1+alpha-alpha*phase**2)/((1+alpha)**2-alpha**2*phase**2)
    return alpha*abs(near)**2


def bare(x,stop,overlap):
    # Full 12 field channels at each of two material sites. Order = A,B,internal.
    route0 = np.array([1.,0,0])
    a = np.array([0.,1.,0])
    b = np.array([0.,overlap,sqrt(1-abs(overlap)**2)])
    down = np.array([[0.,1.],[0.,0.]])
    d1 = np.kron(np.kron(down,np.eye(2)),np.outer(a,route0))
    d2 = np.kron(np.kron(np.eye(2),down),np.outer(b,route0))
    pot = np.zeros((24,24),complex)
    pot[:12,:12] = STRENGTH*(d1+d1.conj().T)
    pot[12:,12:] = STRENGTH*(d2+d2.conj().T)
    total = x+GAP*sum(map(int,stop))
    free = total-GAP*np.repeat([0,1,1,2],3)
    onsite = np.diag([propagator(y,0) for y in free])
    offsite = np.diag([propagator(y,D) for y in free])
    green = np.block([[onsite,offsite],[offsite,onsite]])
    incoming = np.eye(12)[:,3*int(stop,2)]
    phases = np.exp(1j*D*acos(1-x/2))
    pair = np.r_[incoming,phases*incoming]
    src = pot@np.linalg.solve(np.eye(24)-green@pot,pair)
    r,t = np.zeros(12,complex),np.zeros(12,complex)
    for i,y in enumerate(free):
        if 0<y<4:
            z = np.exp(1j*D*acos(1-y/2))
            scale = -1j/np.sqrt(v(x)*v(y))
            r[i] = scale*(src[i]+z*src[i+12])
            t[i] = incoming[i]+scale*(src[i]+z.conj()*src[i+12])
    np.testing.assert_allclose(np.vdot(r,r)+np.vdot(t,t),1,atol=2e-14,rtol=0)
    return r,t


def interval(lo,hi,s2):
    # All functions positive on this part of the upper closed band; x<2.
    vc_min,vc_max = v(lo),v(hi)
    amin=(STRENGTH**2*propagator(hi+GAP,0)/vc_max)**2
    amax=(STRENGTH**2*propagator(lo+GAP,0)/vc_min)**2
    zmin=s2*(STRENGTH**2*propagator(hi+GAP,D)/vc_max)**2
    zmax=s2*(STRENGTH**2*propagator(lo+GAP,D)/vc_min)**2
    bl,bh=1-amax+zmin,1-amin+zmax
    assert bl>0
    return [2*zmin/(bh**2+4*amax),2*zmax/(bl**2+4*amin)]


def run():
    vals = []
    for s2 in (0., .01, .25, 1.):
        overlap = np.sqrt(s2)*np.exp(0.37j)
        for x in (1.74,1.75,1.76):
            r,t=bare(x,'10',overlap)
            np.testing.assert_allclose([abs(r[3])**2,abs(t[3])**2],
                                       [exchange(x,s2)/2]*2,atol=1e-14,rtol=0)
        for x in (.74,.75,.76):
            r,t=bare(x,'11',overlap)
            np.testing.assert_allclose(abs(r[4])**2,near_emission(x),atol=1e-14)
            np.testing.assert_allclose(r[5],0,atol=1e-14)
            expected_tag=np.array([0,overlap,sqrt(1-s2)])
            far_emission=r[6:9]
            np.testing.assert_allclose(far_emission,
                np.vdot(expected_tag,far_emission)*expected_tag,atol=1e-14)
        vals.append(dict(overlap_squared=s2,negative_swap=(1-s2)/2,
                         exchange_center=exchange(1.75,s2),
                         exchange_in_entire_band=interval(1.74,1.76,s2)))
    ready=near_emission(.75)
    # Entire calibration band: bound numerator and denominator via cos(2kd).
    lo,hi=.74,.76
    velocities=[v(lo),v(hi),v(lo+GAP),v(hi+GAP)]
    al,ah=1/max(velocities)**2,1/min(velocities)**2
    cosines=[np.cos(2*D*np.arccos(1-y/2)) for y in (lo,hi)]
    cmin,cmax=min(cosines),max(cosines)
    assert np.pi < 2*D*acos(1-lo/2) < 2*D*acos(1-hi/2) < 1.5*np.pi
    num_low=(1+al)**2+al**2-2*al*(1+al)*cmax
    num_high=(1+ah)**2+ah**2-2*ah*(1+ah)*cmin
    den_low=(1+al)**4+al**4-2*al**2*(1+al)**2*cmax
    den_high=(1+ah)**4+ah**4-2*ah**2*(1+ah)**2*cmin
    emission=[al*num_low/den_high,ah*num_high/den_low]
    ps=interval(1.74,1.76,.01)
    result=dict(center_kinetic_read=1.75,read_band=[1.74,1.76],spacing=D,
        calibration_kinetic=.75,calibration_halfwidth=.01,near_side_one_event=ready,
        two_independent_near_events=ready**2,one_event_entire_band_interval=emission,
        conditional_cases=vals,independent_zero_fault_trials_to_bound_overlap_squared_below_001=
        ceil(log(.05)/np.log1p(-ps[0])),
        hoeffding_qualified_swap_pairs_for_001_overlap_error=ceil(2*log(20)/.01**2))
    def tidy(data):
        if isinstance(data,dict):
            return {k:tidy(vv) for k,vv in data.items()}
        if isinstance(data,list):
            return list(map(tidy,data))
        if isinstance(data,int):
            return data
        return float(f'{data:.10g}')
    return tidy(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    path=HERE/'independent_results.json'
    data=(json.dumps(run(),indent=2)+'\n').encode()
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit('registered route-overlap result differs')
    else:
        path.write_bytes(data)
    print('2092 route-overlap check',hashlib.sha256(data).hexdigest()[:12])
