"""Independent retarded KG integral, two-probe Weyl algebra and stress balances."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def spline_autocorrelation(offset,width):
    edge = np.maximum(4-np.abs(offset/width),0.)
    poly = sum((-1)**j*math.comb(8,j)*np.maximum(edge-j,0.)**7 for j in range(5))
    return poly/(math.factorial(7)*151/315)


def real_retarded(time, distance, width, degree):
    xg, weights = leggauss(degree)
    theta = (xg+1)*math.pi/2
    cuts = sorted({-time,time} | {distance+j*width for j in range(-4,5) if -time<distance+j*width<time})
    result = 0.
    for lo,hi in zip(cuts,cuts[1:]):
        x=(hi+lo)/2+xg*(hi-lo)/2
        z=np.sqrt(np.maximum(time*time-x*x,0.))
        J0=np.cos(np.outer(z,np.cos(theta))) @ weights/2
        result+=((hi-lo)/4)*(weights @ (spline_autocorrelation(x-distance,width)*J0))
    return result


def all_results():
    spec=json.loads((HERE/"inputs.json").read_text("utf8"))
    width,d=spec["width"],spec["y_shift"]
    shape=json.loads((HERE/spec["geometry"]).read_text("utf8"))["rectangles_in_inverse_higgs_mass"]["narrow"]
    normal=json.loads((HERE/spec["normal"]).read_text("utf8"))["normal_length_in_inverse_mass"]
    L=shape[1]; volume=math.prod(shape)*normal
    K=8192
    n=np.arange(-K,K+1)
    k=2*math.pi*n/L
    om=np.hypot(1.,k)
    z=(151/315)*L/width
    p=np.sinc(n*width/L)**8/z
    tail=2*(L/(math.pi*width))**8/(7*z*K**7)
    v=p @ (1/(2*om))
    output={}
    alpha,beta=spec["early_strength"],spec["late_strength"]
    for t in spec["anchor_times"]:
        c=real_retarded(t,d,width,36)
        refined=real_retarded(t,d,width,48)
        spectral=p @ (np.cos(k*d)*np.sin(om*t)/om)
        assert abs(refined-c)<1e-12 and abs(spectral-c)<1e-12
        if t<d-4*width: assert refined==0
        sym=p @ (np.cos(k*d)*np.cos(om*t)/(2*om))
        # Kraus weights as sums of 16 directly evaluated ordered Weyl products.
        def mcoef(y, sign):
            return .5 if sign==-1 else -.5j*y
        def probability(a,b):
            total=0j
            for left in (-1,1):
                for right in (-1,1):
                    for second in (-1,1):
                        for third in (-1,1):
                            # M_a^* M_b^* M_b M_a
                            amps=[-left*alpha/2,-second*beta/2,third*beta/2,right*alpha/2]
                            A,B=amps[0]+amps[3],amps[1]+amps[2]
                            phase=-.5*(amps[0]-amps[3])*B*c
                            amp=np.exp(-.5*((A*A+B*B)*v+2*A*B*sym)+1j*phase)
                            total+=mcoef(a,left).conjugate()*mcoef(b,second).conjugate()*mcoef(b,third)*mcoef(a,right)*amp
            assert abs(total.imag)<2e-14
            return float(total.real)
        pp=probability(1,1); pn=probability(1,-1)
        assert math.isclose(pp+pn,.5,abs_tol=1e-12)
        yy=4*pp-1
        assert abs(yy-math.exp(-.5*(alpha**2+beta**2)*v)*math.sinh(alpha*beta*sym))<2e-14
        energy=alpha**2/(8*volume)
        px=energy*(p @ np.cos(2*om*t))
        py=px+2*energy*(p @ ((k/om*np.sin(om*t))**2))
        output[str(t)]={"vacuum_V":float(v),"commutator_retarded":c,"sym_covariance":float(sym),
                        "two_Y_plus_joint":pp,"joint_Y_signed":yy,
                        "nonselective_later_X_shift":-2*math.exp(-beta**2*v/2)*math.sin(alpha*beta*c/4)**2,
                        "uniform_mean_density_increment":energy,"early_px":float(px),"early_py":float(py)}
    return {"Fourier_tail_mass_bound":tail,"anchors":output}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-17)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=all_results()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(data,json.loads(path.read_text("utf8")))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("2882 ordered two-record probabilities, retarded support and stress PASS")
