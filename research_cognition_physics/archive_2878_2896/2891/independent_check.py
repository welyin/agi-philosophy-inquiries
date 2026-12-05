"""One scalar on a circle: two-arm Weyl Gram, spacelike images and half-box exponents."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE=Path(__file__).resolve().parent
L,W=128.,2.
WEIGHT_NORM=L/W*151/315


def overlap(s):
    u=np.maximum(0.,4-np.abs(s/W))
    return sum((-1)**j*math.comb(8,j)*np.maximum(u-j,0.)**7 for j in range(5))/(math.factorial(7)*151/315)


def crossarm(distance,time,count):
    # Equal-profile spacelike covariance integrated in ordinary position space.
    roots,wg=leggauss(count)
    u=(roots+1)  # 0..2
    answer=0.
    for lo in np.arange(-4*W,4*W,W):
        s=lo+(roots+1)*W/2
        b=wg*overlap(s)*W/2
        for j in range(-3,4):
            r=np.sqrt((distance+s+j*L)**2-time*time)
            vals=np.exp(-np.outer(r,np.cosh(u))) @ wg
            answer+=b@vals/(2*math.pi)
    assert answer>0
    return float(answer)


def gram(v,c,b):
    phases=[(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)]
    a=np.empty((4,4),complex)
    for i,(x,y) in enumerate(phases):
        for j,(xx,yy) in enumerate(phases):
            X,Y=x-xx,y-yy
            a[i,j]=.25*np.exp(-.5*((X*X+Y*Y)*v+2*X*Y*c)+.5j*b*(x+xx)*Y)
    assert min(np.linalg.eigvalsh(a))>-2e-14
    return a


def lattice(spacing):
    ny,nz=round(L/spacing), round(16/spacing)
    y=np.minimum(np.arange(ny),ny-np.arange(ny))*spacing/W
    f=(np.maximum(0,2-y)**3-4*np.maximum(0,1-y)**3)/6
    alt=(f-np.roll(f,ny//2))/math.sqrt(2)
    p=abs(np.fft.fft(alt))**2/(ny*np.dot(alt,alt))
    assert np.max(abs(p[::2]))<1e-30
    ky=2/spacing*np.sin(np.pi*np.arange(ny)/ny)
    kz=2/spacing*np.sin(np.pi*np.arange(nz)/nz)
    half=np.arange(nz//2)
    coeff=np.ones(len(half))/math.sqrt(nz)
    b=0.
    for j in range(1,ny//2,2):
        omega=np.sqrt(1+ky[j]**2+kz**2)
        mat=np.fft.ifft(omega).real[(half[:,None]-half[None,:])%nz]
        b+=p[j]*np.dot(coeff,np.linalg.solve(mat,coeff))  # doubled frequencies and Weyl 1/2
    return float(-math.log1p(math.expm1(-b)/2))


def calculate():
    N=4096
    n=np.arange(-N,N+1)
    k=n*(2*math.pi/L)
    omega=np.hypot(1,k)
    p=np.sinc(n*W/L)**8/WEIGHT_NORM
    hweight=p*(2*(n%2))
    vac=p @ (.5/omega)
    v13=crossarm(64.,0.,48)
    v24=crossarm(64.,0.,72)
    assert abs(v13/v24-1)<1e-12
    Y=np.array([[0,-1j],[1j,0]])
    X=np.array([[0,1],[1,0]])
    results={}
    for t in (.1,8.):
        c13=crossarm(55.,t,48)
        c24=crossarm(55.,t,72)
        assert abs(c13/c24-1)<1e-12
        covariance=p @ (np.cos(k*9)*np.cos(omega*t)/(2*omega))
        b=hweight @ (np.cos(k*9)*np.sin(omega*t)/omega)
        if t<1: assert abs(b)<2e-14; b=0.
        sphase=gram(vac-v24,covariance-c24,b)
        yy=np.trace(sphase@np.kron(Y,Y)).real
        xlate=np.trace(sphase@np.kron(np.eye(2),X)).real
        assert abs(yy-math.exp(-vac)*math.sinh(covariance))<1e-13
        delta_yy=math.exp(-vac)*(math.expm1(v24)*math.sinh(covariance)
            +math.exp(v24)*(2*math.sinh(covariance)*math.sinh(c24/2)**2
                             -math.cosh(covariance)*math.sinh(c24)))
        nearest=math.sqrt((55-8)**2-t*t)
        tailmax=lambda r:(W/(151/315))/math.pi*math.sqrt(math.pi/(2*r))*math.exp(-r)/(1-math.exp(-L))
        # At +55 and -73 both contributions fit the two-sided image majorant.
        vu,cu=tailmax(56),tailmax(nearest)
        trace_bound=.5*math.sqrt(.5*vu*vu+(vu+cu)**2)
        assert 0<v24<vu and 0<c24<cu
        dy=hweight@((k/omega*np.sin(omega*t))**2)/(4*4096)
        olddy=p@((k/omega*np.sin(omega*t))**2)/(4*4096)
        assert abs(dy-olddy)<2e-16
        results[str(t)]=dict(arm_to_opposite_late_W=c24,signed_YY_from_Gram=float(yy),
                             crossarm_correction_to_YY=delta_yy,nonselective_late_X=float(xlate),
                             trace_distance_pointer_bound=trace_bound,
                             normalized_density_trace=float(np.trace(sphase).real),
                             homogeneous_added_py_minus_px=float(dy))
    assert abs(hweight.sum()-1)<2e-14
    cuts=[.5,.25,.125]
    kappa=(math.sqrt(1+4*56**2)-1)/(2*56)
    strip=math.exp(-56*kappa)/(2*math.sqrt(1-kappa*kappa)*(-math.expm1(-128*kappa)))
    return dict(equal_time_opposite_packet_covariance=v24,menus=results,
                two_arm_field_work=float(hweight.sum()/8),
                one_field_halfz_lattice_excess_S2={str(a):lattice(a) for a in cuts},
                contour_kappa=kappa,continuum_halfz_abs_S2_difference_bound=strip/2)


def matches(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(matches(x[k],y[k]) for k in x)
    return math.isclose(x,y,rel_tol=3e-10,abs_tol=2e-45)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    out=HERE/"independent_results.json"
    if args.check:
        assert matches(result,json.loads(out.read_text("utf8")))
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2891 Gram, real-space images, source and finite region entropy PASS")
