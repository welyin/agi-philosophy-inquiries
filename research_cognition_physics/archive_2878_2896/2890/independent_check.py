"""Time-integrate the masked lattice drive, then overlap its four coherent histories."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SIGNS=list(itertools.product((-1,1), repeat=2))


def spline_spectrum(length, size, width):
    y = np.arange(size)*length/size
    y[y >= length/2] -= length
    u = abs(y)/width
    f = (np.maximum(2-u,0)**3 - 4*np.maximum(1-u,0)**3)/6
    f /= np.linalg.norm(f)
    return y, np.fft.fft(f,norm="ortho")


def lattice_pulse(length, width, step, duration, side, degree):
    n = round(length/step)
    y, f = spline_spectrum(length,n,width)
    k = np.fft.fftfreq(n,d=step)*2*np.pi
    om = np.hypot(1,2*np.sin(k*step/2)/step)
    nodes, quadr = np.polynomial.legendre.leggauss(degree)
    u = (nodes+1)/2
    prob = quadr*np.exp(-1/(u*(1-u)))
    prob /= sum(prob)
    # The same translated station is constructed later by a spectral phase.
    mask = abs(y) <= 2*width+step
    z = np.zeros(n,dtype=complex)
    for t, mass in zip(side*duration*u,prob):
        U = np.fft.ifft(f*np.cos(om*t),norm="ortho").real*mask
        P = -np.fft.ifft(f*np.sin(om*t)/om,norm="ortho").real*mask
        zu = np.fft.fft(U,norm="ortho")/np.sqrt(2*om)
        zp = 1j*np.fft.fft(P,norm="ortho")*np.sqrt(om/2)
        z += mass*np.exp(1j*om*t)*(zu+zp)
    return k,om,-.5j*z


def gram(a,b):
    states = [x*a+y*b for x,y in SIGNS]
    phases = [x*y*np.vdot(a,b).imag for x,y in SIGNS]
    matrix = np.empty((4,4), dtype=complex)
    for i,zi in enumerate(states):
        for j,zj in enumerate(states):
            delta = zi-zj
            matrix[i,j] = np.exp(-np.vdot(delta,delta).real/2
                +1j*(phases[i]-phases[j]+np.vdot(zj,zi).imag))
    assert np.linalg.eigvalsh(matrix).min() >= -1e-12
    return matrix


def solve(continuum_n,degree):
    old=json.loads((HERE/"../2882/inputs.json").read_text("utf8"))
    length,step=128.,.25
    duration=old["pulse_width"]
    out={}
    for w,d,ts in [(8,33,[.05,.1,8.,28.]),(2,9,[.05,.1,8.])]:
        k,omega,early=lattice_pulse(length,w,step,duration,-1,degree)
        _,_,late=lattice_pulse(length,w,step,duration,1,degree)
        _,f = spline_spectrum(length,continuum_n,w)
        kc=2*np.pi*np.fft.fftfreq(continuum_n,d=length/continuum_n)
        oc=np.hypot(1,kc)
        early_c=-.5j*f/np.sqrt(2*oc)
        for t in ts:
            b=late*np.exp(1j*(omega*t-k*d))
            bc=early_c*np.exp(1j*(oc*t-kc*d))
            diff=gram(early,b)-gram(early_c,bc)
            absolute=abs(diff)
            lower=absolute.max()/2
            upper=np.linalg.eigvalsh(absolute)[-1]/2
            # The same fixed equal superposition of all four histories gives a trace distance.
            uniform=np.sum(abs(np.linalg.eigvalsh(diff)))/8
            out[f"w{w}_T{t:g}"]={"largest_pair_lower":float(lower),
                "uniform_control_witness":float(uniform),"strategy_upper":float(upper)}
    return out


def compare(a,b):
    for menu in a:
        for k in a[menu]:
            assert math.isclose(a[menu][k],b[menu][k],abs_tol=3e-13,rel_tol=4e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=solve(32768,72)
    compare(answer,solve(16384,64))
    target=HERE/"independent_results.json"
    if args.check:
        compare(answer,json.loads(target.read_text("utf8")))
    else:
        target.write_text(json.dumps(answer,indent=2)+"\n","utf8")
    print("2890 four conditional histories and restricted-process distances passed")

