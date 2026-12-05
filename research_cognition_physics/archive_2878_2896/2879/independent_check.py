"""Independent causal kernel, exact profile norm and sampled lattice dispersion."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent
L=128.
N=512
A=L/N
DT=.2
K=4096


def cardinal(order, u):
    # Reflection keeps the truncated-power polynomial well conditioned near its edge.
    u=order/2-np.abs(u)
    ans=np.zeros_like(u,dtype=float)
    for j in range(order//2+1):
        ans+=(-1)**j*math.comb(order,j)*np.maximum(u-j,0.)**(order-1)
    return ans/math.factorial(order-1)


def fourier(w,t,d):
    n=np.arange(-K,K+1)
    k=n*2*np.pi/L
    z=L*151/(315*w)
    p=np.sinc(n*w/L)**8/z
    om=np.hypot(1.,k)
    y=A*np.arange(-N//2,N//2)
    samples=cardinal(4,y/w)
    k2=2*np.pi*np.fft.fftfreq(N,d=A)
    p2=abs(np.fft.fft(samples))**2
    p2/=sum(p2)
    om2=np.hypot(1.,2*np.sin(A*k2/2)/A)
    def moments(k,p,om):
        measure=p*np.sinc(om*(DT/2)/np.pi)**2
        cov=float(sum(measure/(2*om)))
        com=float(sum(measure*np.cos(k*d)*np.cos(om*t)))
        return com,cov,math.exp(-cov/2)*math.sin(com)
    tail=2*(L/(np.pi*w))**8/(7*K**7*z)
    return moments(k,p,om),moments(k2,p2,om2),tail


def local_cont(w,t,d):
    # The triangular average of the time-differentiated retarded Green function.
    tg,tw=leggauss(18)
    xg,xw=leggauss(34)
    th=np.pi*np.arange(1,49)/49
    weights=np.sin(th)**2/49
    breaks=sorted(set([t-DT,t,t+DT]+[
        abs(d+w*j) for j in range(-4,5) if t-DT<abs(d+w*j)<t+DT]))
    def corr(x):
        return cardinal(8,(x-d)/w)/(151/315)
    val=0.
    for a,b in zip(breaks,breaks[1:]):
        ts=(a+b+(b-a)*tg)/2
        for tau,wt in zip(ts,tw):
            knots=sorted(set([-tau,tau]+[d+j*w for j in range(-4,5) if -tau<d+j*w<tau]))
            integral=0.
            for left,right in zip(knots,knots[1:]):
                xs=(left+right+(right-left)*xg)/2
                if not np.any(corr(xs)):
                    continue
                arg=np.sqrt(np.maximum(tau*tau-xs*xs,0.))
                j1_over_z=np.cos(np.outer(arg,np.cos(th)))@weights
                integral+=(right-left)*np.dot(xw,corr(xs)*j1_over_z)/2
            raw=.5*(corr(tau)+corr(-tau)-tau*integral)
            val+=(b-a)/2*wt*(DT-abs(tau-t))/DT**2*raw
    return float(val)


def uniform(w,tmax):
    j=np.rint(np.fft.fftfreq(N)*N)
    k=2*np.pi*j/L
    z=L*151/(315*w)
    low=np.sinc(j*w/L)**8/z
    y=A*np.arange(-N//2,N//2)
    lattice=abs(np.fft.fft(cardinal(4,y/w)))**2
    lattice/=sum(lattice)
    om=np.hypot(1.,k)
    omd=np.hypot(1.,2*np.sin(k*A/2)/A)
    residual=sum(low*abs(om-omd))
    nyq_tail=2*(L/(np.pi*w))**8/(7*(N//2-1)**7*z)
    measure_gap=sum(abs(lattice-low))+nyq_tail+1e-13
    c_err=measure_gap+tmax*residual
    v_err=.5*measure_gap+(.5+DT/6)*residual
    return {'sampled_weight_l1_plus_high_tail':measure_gap,'weighted_frequency_difference':residual,
            'uniform_held_probability_difference_upper':c_err+.5*v_err}


def discrete_early():
    # Integer weights for the sampled cubic and exact signed powers of the Jacobi matrix.
    weights=[]
    for j in range(-N//2,N//2):
        u=64-abs(j)
        weights.append(sum((-1)**i*math.comb(4,i)*max(u-32*i,0)**3 for i in range(3)))
    norm=sum(x*x for x in weights)
    target=weights[-132:]+weights[:-132]
    state=weights
    t,dt=Fraction(1,2),Fraction(1,5)
    val=Fraction()
    last=40
    for order in range(last+1):
        power=2*order+2
        moment=((t+dt)**power+(t-dt)**power-2*t**power)/(dt**2*power*(power-1))
        coef=Fraction((-1)**order*sum(x*y for x,y in zip(state,target)), norm*math.factorial(power-2))
        val+=moment*coef
        state=[33*v-16*(state[i-1]+state[(i+1)%N]) for i,v in enumerate(state)]
    # |t+s| sqrt(65) < 6; holding the bound at 6 also covers the time average.
    err=6.**(2*last+2)/math.factorial(2*last+2)/(1-36/((2*last+3)*(2*last+4)))
    assert float(val)>err
    return float(val),err


def calculate():
    rows=[]
    for width,t,d in [(8,.5,33),(8,28,33),(2,8,9)]:
        cont,lat,tail=fourier(width,t,d)
        causal=local_cont(width,t,d)
        assert abs(causal-cont[0])<=1e-12+tail
        if t==.5:
            cc,err=discrete_early()
            assert causal==0 and err<1e-50
            lat=(cc,lat[1],math.exp(-lat[1]/2)*math.sin(cc))
            cont=(0.,cont[1],0.)
        rows.append(dict(w=width,t=t,d=d,continuum_causal_response=causal,
                         continuum_noise=cont[1],continuum_ticket=cont[2],
                         lattice_ticket=lat[2],ticket_change=lat[2]-cont[2],continuum_weight_tail=tail))
    return {'readouts':rows,'w8_uniform_0p2_to_8':uniform(8,8)}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,list):
        for i,j in zip(a,b,strict=True): same(i,j)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-15)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    path=HERE/'independent_results.json'
    val=calculate()
    if cli.parse_args().check:
        same(val,json.loads(path.read_text(encoding='utf8')))
    else:
        path.write_text(json.dumps(val,indent=2)+'\n',encoding='utf8')
    print('2879 independent slab causal kernel and spectral error PASS')
