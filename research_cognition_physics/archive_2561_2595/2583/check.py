"""Neutral scalar scattering and a number-resolved external reference test."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def greybody(omega, ell, step, outer, log_gap):
    """h=1. Match the horizon ingoing solution to asymptotic flux waves."""
    orbital = ell*(ell+1)
    x0 = 1+math.exp(log_gap)+log_gap
    x1 = outer+math.log(outer-1)
    steps = math.ceil((x1-x0)/step)
    dx = (x1-x0)/steps
    def rhs(z,u,v):
        radius=1+math.exp(z)
        f=1-1/radius
        potential=f*(orbital/radius**2 + 1/radius**3)
        return 1/radius, v, (potential-omega**2)*u
    z,u,v = log_gap, 1+0j, -1j*omega
    for _ in range(steps):
        a,b,c=rhs(z,u,v)
        d,e,f=rhs(z+dx*a/2,u+dx*b/2,v+dx*c/2)
        k,l,m=rhs(z+dx*d/2,u+dx*e/2,v+dx*f/2)
        n,o,p=rhs(z+dx*k,u+dx*l,v+dx*m)
        z += dx*(a+2*d+2*k+n)/6
        u += dx*(b+2*e+2*l+o)/6
        v += dx*(c+2*f+2*m+p)/6
    radius = 1+math.exp(z)
    assert abs(radius-outer) < 5e-6
    coeff=[1+0j]
    for n in range(6):
        prev=coeff[n-1] if n else 0j
        coeff.append(((n*(n+1)-orbital)*coeff[n]-n*n*prev)/(2j*omega*(n+1)))
    wave=sum(a/radius**j for j,a in enumerate(coeff))
    deriv=sum(-j*a/radius**(j+1) for j,a in enumerate(coeff))
    phase=cmath.exp(1j*omega*x1)
    out=phase*wave
    dout=phase*(1j*omega*wave+(1-1/radius)*deriv)
    incoming,reflected=np.linalg.solve([[out.conjugate(),out],[dout.conjugate(),dout]],[u,v])
    gamma=1/abs(incoming)**2
    assert abs(abs(incoming)**2-abs(reflected)**2-1)<5e-7
    return float(gamma)


def records(gamma, bath, xi):
    eta=1-gamma
    d=gamma*bath
    g=1+d
    a=eta/g
    den=a+(1-a)*d
    t=a/den
    q21=3*d*den/g**4
    # Reverse: from the maximally mixed two-boson sector one excitation survives,
    # or both are lost in the auxiliary vacuum loss before the amplifier.
    q12=(2*a*(1-a)+2*d*(1-a)**2)/g**3
    p1=2*(1-xi)**2*xi
    p2=3*(1-xi)**2*xi**2
    ratio=p1*q21/(p2*q12)
    xh=bath/(1+bath)
    assert abs(ratio-xh/xi)<1e-11
    fidelity=(1+2*t)/4
    assert (fidelity>0.5)==(eta>gamma*bath)
    return dict(gamma=gamma,bath_population=bath,cloner_weight=t,
                conditional_1_to_2=q21,conditional_2_to_1=q12,
                all_starts_plus_branch=p1*q21,all_starts_plus_and_split=p1*q21/2,
                all_starts_reverse=p2*q12,plus_to_reverse=ratio,
                conditional_old_partner_fidelity=fidelity,
                mean_exterior_energy_change_thermal_in_quanta=2*gamma*(bath-xi/(1-xi)))


def run():
    cfg=json.loads((BASE/'inputs.json').read_text(encoding='utf-8'))
    w=cfg['omega_h']
    xi=cfg['x_in']
    low_res=greybody(w,1,0.04,100,-23)
    central=greybody(w,1,0.02,155,-28)
    high_res=greybody(w,1,0.01,200,-31)
    assert max(abs(low_res-high_res),abs(central-high_res))<2e-7
    records_ideal=records(high_res,1/math.expm1(4*math.pi*w),xi)
    def packet(quadrature_order):
        nodes,weights=np.polynomial.legendre.leggauss(quadrature_order)
        gamma=0
        population=0
        for node,weight in zip(nodes,weights):
            frequency=w+cfg['half_band_h']*node
            transfer=greybody(frequency,1,0.03,120,-26)
            gamma+=weight*transfer/2
            population+=weight*transfer/(2*math.expm1(4*math.pi*frequency))
        return records(float(gamma),float(population/gamma),xi)
    narrow=packet(7)
    coarse=packet(4)
    assert max(abs(coarse[k]-v) for k,v in narrow.items())<1e-8
    def fmt(item):
        if isinstance(item,dict):
            return {k:fmt(v) for k,v in item.items()}
        return float(f'{item:.8g}')
    beta_i=-math.log(xi)/w
    def source_excess(center):
        u,weights=np.polynomial.legendre.leggauss(7)
        measured=[]
        for node,weight in zip(u,weights):
            freq=center+cfg['half_band_h']*node
            transfer=greybody(freq,1,0.03,120,-26)
            measured.append((weight/2,freq,transfer))
        reflected=sum(weight*(1-transfer) for weight,_,transfer in measured)
        population=1/math.expm1(beta_i*center)
        absorbed=sum(weight*(1-transfer)*freq*transfer for weight,freq,transfer in measured)/reflected
        return float(2*population*absorbed)
    first=source_excess(w)
    second=source_excess(cfg['area_holdout_omega_h'])
    return fmt(dict(monochromatic=records_ideal, finite_packet=narrow,
                    area_holdout=dict(first_absorbed_excess=first,second_absorbed_excess=second,
                                      predicted_ratio_of_area_changes=second/first),
                    lower_exterior_energy_gain_if_all_input_accounted=w-3*cfg['half_band_h'],
                    radial_check=dict(coarse=low_res,medium=central,fine=high_res)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    results=run()
    content=json.dumps(results,indent=2)+'\n'
    path=BASE/'results.json'
    if args.check:
        assert results==json.loads(path.read_text(encoding='utf-8'))
    else:
        path.write_text(content,encoding='utf-8')
    print('2583 main',hashlib.sha256(content.encode()).hexdigest()[:12])
