"""Null Born–Infeld pump, Gauss-compatible light, chirped scalar beams and physical widths."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
ETA=np.diag([0.,0.,1.,1.])
ETA[0,1]=ETA[1,0]=-1.


def h(u):
    if 0 < u < 1:
        return np.exp(1-1/(4*u*(1-u)))
    return 0.


def kappa(u):
    return (P["gamma"]*h(u)/P["b"])**2


def hessian_check():
    rng=np.random.default_rng(2641)
    b=P["b"]
    errors=[]
    for q in ([0.3,-0.7],[1.,.4],[-.2,.76]):
        pump = np.zeros((4,4))
        pump[0,2:]=q
        pump[2:,0]=-np.array(q)
        G=ETA-pump@ETA@pump/b**2
        gi=np.linalg.inv(G)
        def lag(field):
            return -b*b*np.sqrt(-np.linalg.det(ETA+field/b))
        for _ in range(8):
            m=rng.normal(0,.4,(4,4))
            f=m-m.T
            d=0.0002
            diff=(lag(pump+d*f)+lag(pump-d*f)-2*lag(pump))/(2*d*d)
            prediction=-np.sum(f*(gi@f@gi))/4
            errors.append(abs(diff-prediction))
    assert max(errors)<3e-7
    return max(errors)


def transport(s,nsteps):
    U=P["U"]
    step=U/nsteps
    state=np.eye(2)
    def rhs(u,z):
        return np.array([[0.,1.],[s*kappa(u),0.]])@z
    for n in range(nsteps):
        u=n*step
        k1=rhs(u,state)
        k2=rhs(u+step/2,state+step*k1/2)
        k3=rhs(u+step/2,state+step*k2/2)
        k4=rhs(u+step,state+step*k3)
        state+=step*(k1+2*k2+2*k3+k4)/6
    assert abs(np.linalg.det(state)-1)<1e-10
    return state[0]


def fourier_variance(s,omega,chirp,mass):
    """Independent 1D Fourier split-step solution along the factorized y axis."""
    count=P["grid"]
    dy=2*P["half_width"]/count
    y=np.arange(count)*dy-P["half_width"]
    p=2*np.pi*np.fft.fftfreq(count,d=dy)
    sigma=P["position_sigma"]
    wave=np.exp(-y*y/(4*sigma**2)+1j*chirp*y*y/2)
    wave/=np.sqrt(dy*np.vdot(wave,wave).real)
    steps=P["steps"]
    dt=P["U"]/steps
    # Two half potential kicks and one exact kinetic step at the midpoint.
    free=np.exp(-1j*dt*(p*p+mass*mass)/(2*omega))
    for n in range(steps):
        half=np.exp(.25j*dt*omega*s*kappa((n+.5)*dt)*y*y)
        wave=half*np.fft.ifft(free*np.fft.fft(half*wave))
    prob=abs(wave)**2
    assert abs(dy*sum(prob)-1)<1e-10
    return dy*np.dot(y*y,prob)


def moments(s,mass):
    weights=np.asarray(P["weights"])
    freqs=np.asarray(P["frequencies"])
    sigma=P["position_sigma"]
    beta=P["chirp"]
    A,B=transport(s,2*P["steps"])
    coarse=transport(s,P["steps"])
    assert np.max(np.abs(coarse-[A,B]))<1e-9
    var_p=1/(4*sigma**2)+(beta*sigma)**2
    predicted=[]
    fft=[]
    for sign in (1,-1):
        variance=A*A*sigma**2+(B/freqs)**2*var_p+sign*2*A*B/freqs*beta*sigma**2
        predicted.append(np.dot(weights,variance))
        fft.append(np.dot(weights,[fourier_variance(s,w,sign*beta,mass) for w in freqs]))
    assert np.max(np.abs(np.array(fft)-predicted))<3e-5
    return {"A":A,"B":B,"width_squared":predicted,"fourier_width_squared":fft,
            "opposite_chirp_difference":predicted[0]-predicted[1],"ratio":A*B/P["U"]}


def intervals(branch,zero):
    error=2*P["per_variance_error"]
    num=branch["opposite_chirp_difference"]
    denom=zero["opposite_chirp_difference"]
    return [(num-error)/(denom+error),(num+error)/(denom-error)]


def run():
    hessian_error=hessian_check()
    zero=moments(0,0)
    light=moments(1,0)
    shared=moments(1,P["mass"])
    other=moments(1+P["lambda"],P["mass"])
    ci_shared=intervals(shared,zero)
    ci_other=intervals(other,zero)
    assert ci_shared[1]<ci_other[0]
    for branch in (light,shared,other):
        assert np.isclose(branch["opposite_chirp_difference"]/zero["opposite_chirp_difference"],
                          branch["ratio"])
    assert np.max(abs(np.asarray(shared["fourier_width_squared"])-light["fourier_width_squared"]))<1e-10
    return {"round":2641,"BI_hessian_absolute_error_below":3e-7,
            "observed_Hessian_error":hessian_error,"zero":zero,"light":light,
            "shared_mass":shared,"competing_mass":other,
            "bounded_reading_intervals":{"shared":ci_shared,"competitor":ci_other},
            "cross_species_ratio":other["ratio"]/light["ratio"]}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),7)
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    target=HERE/"results.json"
    if args.check:
        assert result==json.loads(target.read_text(encoding="utf-8-sig"))
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()