"""Independent forward propagation Jacobian and direct phase-sensitive window quadrature."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def integrate(fn,left,right):
    nodes,w=np.polynomial.legendre.leggauss(56)
    return (right-left)*np.dot(w,fn((right+left)/2+(right-left)*nodes/2))/2


def run():
    rng=np.random.default_rng(2753)
    # Numerically change retarded variables by integrating over the emitter's clock.
    ratios=[]
    for _ in range(12):
        q=rng.normal(size=3)
        energy=np.sqrt(1+q@q)
        coupling=rng.uniform(.3,2.)
        n=np.array([0.,0.,1.])
        pol=np.array([1.,1j,0.])/np.sqrt(2)
        contraction=coupling*(q@pol)**2/energy
        doppler=1-n@q/energy
        omega=.47
        low,high=.17,1.53
        numerical=integrate(lambda t:contraction*np.exp(1j*omega*doppler*t),
                              low/doppler,high/doppler)
        dest=coupling*(q@pol)**2/(energy-q@n)
        predicted=integrate(lambda u:dest*np.exp(1j*omega*u),low,high)
        assert np.isclose(numerical,predicted)
        ratios.append(doppler)
    b=.7
    before=.29-.41j
    after=-.61+.2j
    C=after-before
    extra=.13-.19j
    def central(t):
        y=(t+b)/(2*b)
        return before*(1-y)+after*y+4*extra*y*(1-y)
    def measurement(omega,U):
        expo=lambda x:np.exp(1j*omega*x)
        left=integrate(lambda x:before*(x+b+U)/U*expo(x),-b-U,-b)
        mid=integrate(lambda x:central(x)*expo(x),-b,b)
        right=integrate(lambda x:after*(b+U-x)/U*expo(x),b,b+U)
        return -1j*omega*(left+mid+right)
    cases=[]
    for omega,U in ((.37,4.),(.08,2*np.pi/.08),(.15,2*np.pi/.15),(.35,6*np.pi/.35)):
        M=measurement(omega,U)
        factor=np.sinc(omega*U/(2*np.pi))
        out=factor*(before*np.exp(-1j*omega*(b+U/2))-after*np.exp(1j*omega*(b+U/2)))
        f=lambda x:np.exp(1j*omega*x)
        rest=-1j*omega*(integrate(lambda x:(central(x)-before)*f(x),-b,0.)
                         +integrate(lambda x:(central(x)-after)*f(x),0.,b))
        assert abs(M-C-out-rest)<2e-12
        err=omega*(integrate(lambda x:np.abs(central(x)-before),-b,0.)
                  +integrate(lambda x:np.abs(central(x)-after),0.,b))
        assert abs(rest)<=err+1e-15
        cases.append({"omega":omega,"window_length":round(U,8),"outer_magnitude":round(abs(out),9),
                      "total_error":round(abs(M-C),9),"central_bound":round(err,9)})
    # Fixed finite leg and fixed receiver width give zero M in the soft-frequency limit.
    vanish=abs(measurement(1e-6,4.))
    assert vanish<1e-5 and abs(C)>.5
    return {"round":2753,"direct_clock_jacobian_checks":len(ratios),"finite_phase_reconstructions":cases,
            "fixed_width_absolute_signal_at_low_omega":round(float(vanish),10)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2753 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
