"""Finite force-pair contacts with an independent upstream phase reference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EX, EY, EZ = np.eye(3)


def actuators(source, centre, gain):
    dirs = (EX, EY) if source=="planar" else ((EX+EZ)/math.sqrt(2),(EZ-EX)/math.sqrt(2))
    return [(centre, direction, sign*gain) for sign,direction in zip((1,-1),dirs)]


def read(rods, k, b):
    spatial_force = np.zeros(3, complex)
    stress = np.zeros((3,3), complex)
    moment = np.zeros((3,3), complex)
    net = np.zeros(3,complex)
    torque = np.zeros(3,complex)
    for centre, direction, gain in rods:
        for sign in (-1,1):
            point = centre+sign*b*direction/2
            force = sign*gain*direction
            spatial_force += force*np.exp(-1j*k*point[2])
            net += force
            torque += np.cross(point,force)
            moment += np.outer(force,point)
        z = k*b*direction[2]/2
        stress += gain*b*np.outer(direction,direction)*np.sinc(z/math.pi)*np.exp(-1j*k*centre[2])
    np.testing.assert_allclose(spatial_force,-1j*k*stress[:,2],atol=2e-15)
    np.testing.assert_allclose(net,0,atol=3e-15)
    np.testing.assert_allclose(torque,0,atol=1e-18)
    tt = stress[:2,:2]-np.eye(2)*np.trace(stress[:2,:2])/2
    return spatial_force[0],np.vdot(tt,tt).real/(2*b*b),moment/b


def parts(z):
    return [float(z.real),float(z.imag)]


def calculate():
    speed0, f0, eps = 2884.,20.e6,.08
    lam0 = speed0/f0
    b, d, delay = .05*lam0,lam0/3,1/(4*f0)
    gain0=2*eps*math.sin(math.pi/3)
    origin = np.zeros(3)
    planar=actuators("planar",origin,1)
    bright=actuators("bright",origin,1)
    rows=[]
    for speed,freq in [(speed0, f0),(2789.,f0),(speed0,19.5e6),(speed0,20.5e6)]:
        phase=np.exp(2j*math.pi*freq*delay)
        one=planar+actuators("bright",origin,gain0)
        dipoles=actuators("bright",EZ*d/2,eps*phase)+actuators("bright",-EZ*d/2,-eps*phase)
        other=planar+dipoles
        ratios=[]
        for sign in (1,-1):
            k=sign*2*math.pi*freq/speed
            bright_signal, bright_tt, _ = read(bright,k,b)
            first,first_tt,_=read(one,k,b)
            second,second_tt,_=read(other,k,b)
            _,_,moment=read(dipoles,k,b)
            np.testing.assert_allclose(moment,0,atol=3e-16)
            np.testing.assert_allclose([bright_tt,first_tt,second_tt],[0,1,1],atol=2e-14)
            a1,a2=first/bright_signal,second/bright_signal
            expected=-2j*eps*phase*math.sin(k*d/2)
            np.testing.assert_allclose([a1,a2],[gain0,expected],atol=5e-14)
            ratios.append(dict(direction=sign,one=parts(a1),two=parts(a2),
                               one_power=abs(a1)**2,two_power=abs(a2)**2,
                               TT_planar_plus_leak=second_tt))
        rows.append(dict(speed_m_s=speed,frequency_MHz=freq/1e6,ratios=ratios))
    return dict(f0_MHz=f0/1e6, epsilon=eps, shear_admixture=gain0, spacing_um=d*1e6,
                arm_um=b*1e6,delay_ns=delay*1e9,
                backwards_complex_separation_at_design=2*gain0,rows=rows)


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            check(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=3e-13,rtol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    result=calculate()
    if args.check:
        check(result,json.loads(out.read_text(encoding="utf-8")))
        print("3654 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
