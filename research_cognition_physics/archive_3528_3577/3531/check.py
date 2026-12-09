"""Correlated finite-N pulsating BFSS blocks, on-shell trace and resonant clock exchange."""
import argparse
import json
import math
import runpy
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"inputs.json").read_bytes())
prior=runpy.run_path(str(ROOT/CFG["upstream"]))


def oscillator(n):
    # Dimensionless q(0)=1, p(0)=0; T/4 after regularizing the turning point.
    u,w=np.polynomial.legendre.leggauss(64)
    x=(1+u)/2
    period=4*sum(w/np.sqrt(4-6*x*x+4*x**4-x**6))
    dt=period/n
    y=np.array([1.,0.])
    arr=[]
    def deriv(y):
        return np.array([y[1],-2*y[0]**3])
    for _ in range(n):
        arr.append(y.copy())
        a=deriv(y)
        b=deriv(y+dt*a/2)
        c=deriv(y+dt*b/2)
        d=deriv(y+dt*c)
        y+=dt*(a+2*b+2*c+d)/6
    assert np.linalg.norm(y-arr[0])<2e-9
    q,p=np.array(arr).T
    assert max(abs(q**4+p*p-1))<1e-10
    return q,p,period


def fields(n,q,p):
    J=prior["spin"](n)
    return np.array([*(p*J),*[1j*q*q*(J[i]@J[j]-J[j]@J[i]) for i,j in prior["PAIRS"]]])


def calculate():
    N=CFG["phase_samples"]
    a=CFG["radius_amplitude"]
    na,nb=CFG["rank_a"],CFG["rank_b"]
    R=CFG["light_front_radius"]
    ca,cb=(na**2-1)/4,(nb**2-1)/4
    ua,ub=ca*(ca-1/3),cb*(cb-1/3)
    q,p,T=oscillator(N)
    C=p*p-q**4
    S=-2*p*q*q
    assert abs(C.mean()-1/3)<1e-9 and abs(S.mean())<1e-9
    assert abs(np.mean(S*S)-8/21)<1e-9
    def coeff(dot,amp_b=a):
        return 24*na*nb*(ua*a**8+ub*amp_b**8+ca*cb*(a*amp_b)**4*(4/3+2*dot))
    spectra=abs(np.fft.fft(C)/N)**2+abs(np.fft.fft(S)/N)**2
    freq=np.fft.fftfreq(N,1/N)
    # Real autocorrelation and angular derivatives, theta in radians.
    def corr(theta,k=0):
        return float(sum((1j*freq)**k*spectra*np.exp(1j*freq*theta)).real)
    for i,j in [(0,0),(0,N//4),(N//16,N//7),(N//3,N//5),(N//4,N//4)]:
        A=fields(na,a*q[i],a*a*p[i])
        B=fields(nb,a*q[j],a*a*p[j])
        raw=prior["contract"](prior["direct_trace"](prior["relative_fields"](A,B))).sum()
        assert abs(raw-coeff(C[i]*C[j]+S[i]*S[j]))<1e-8
    assert abs(corr(0)-1)<1e-9 and abs(corr(math.pi)-5/21)<1e-9
    omega=2*math.pi*a/T
    energy_a=na*ca*a**4/(2*R)
    energy_b=nb*cb*a**4/(2*R)
    # E ~ J^(4/3), hence J=4E/(3 omega) and d omega/dJ=omega/(3J).
    action_a,action_b=4*energy_a/(3*omega),4*energy_b/(3*omega)
    G=omega/3*(1/action_a+1/action_b)
    w_factor=48*na*nb*ca*cb*a**8
    runs=[]
    for sep in CFG["separations"]:
        coupling=5/(128*sep**7)
        lib=math.sqrt(-coupling*G*w_factor*corr(0,2))
        samples=[]
        for turns in CFG["phase_turns"]:
            t=2*math.pi*turns
            W=coeff(corr(t))
            power=-omega*coupling*w_factor*corr(t,1)
            derivative=(corr(t+.00001)-corr(t-.00001))/.00002
            assert abs(derivative-corr(t,1))<2e-8
            samples.append({"phase_turns":turns,"mean_W":W,"mean_radial_force":-7*coupling*W/sep,
                            "resonant_power_A":power})
        runs.append({"b":sep,"uncorrelated_W":coeff(1/9),"small_phase_frequency":lib,
                     "small_phase_period_in_free_cycles":omega/lib,"samples":samples})
    # Directly sample a slightly detuned pair, retaining both clocks and their initial phase.
    ratio=CFG["detuning_amplitude_ratio"]
    detuned=[]
    for cycles in CFG["detuning_windows"]:
        i=np.arange(cycles*320,dtype=float)
        left=i*N/320
        right=left*ratio
        # First-order interpolation is used for this finite-time numerical check only.
        def slow(series,index):
            return np.interp(index%N,np.arange(N+1),np.append(series,series[0]))
        observed=np.mean(slow(C,left)*slow(C,right)+slow(S,left)*slow(S,right))
        detuned.append({"cycles":cycles,"cross_clock_correlation":observed,
                        "mean_W":coeff(observed,a*ratio),"uncorrelated_W":coeff(1/9,a*ratio)})
    return {"free_period":T/a,"free_angular_frequency":omega,"energies":[energy_a,energy_b],
            "actions":[action_a,action_b],"same_phase_correlation":corr(0),
            "half_period_correlation":corr(math.pi),"independent_correlation":1/9,
            "zero_lag_correlation_curvature":corr(0,2),"runs":runs,"detuned":detuned}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-14,rel_tol=2e-7)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    args=arg.parse_args()
    out=calculate()
    dest=ROOT/"results.json"
    if args.check:
        assert close(out,json.loads(dest.read_bytes()))
        print("3531 resonant quartic matrix exchange and held clock phases checked")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
