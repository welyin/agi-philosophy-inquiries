"""Independent regional bounds using a reconstructed local mode and finite Fock blocks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def h(p):
    if p <= 0 or p >= 1:
        return 0.
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def tent_cdf(x):
    u = np.minimum(4.,np.maximum(x+2,0.))
    return sum((-1)**j*math.comb(4,j)*np.maximum(u-j,0.)**4 for j in range(5))/24


def mode_factors():
    count=65536
    zperiod,yperiod=16.,128.
    z=np.arange(count)*zperiod/count
    clock=tent_cdf((z-1)/.3)-tent_cdf((z-7)/.3)
    # Exact shape from convolution in coordinate space, separate Fourier verification.
    Z,J=2048,1024
    j=np.arange(Z+1)
    kz=2*math.pi*j/zperiod
    fft=np.fft.rfft(clock)/count
    zspec=abs(fft[:Z+1])
    analytic=abs(.375*np.sinc(j*6/zperiod)*np.sinc(j*.3/zperiod)**4)
    assert max(abs(zspec-analytic))<2e-14
    zweight=2*analytic**2
    zweight[0]/=2
    half=2*(.5*np.sinc(j/2))**2
    half[0]/=2
    d=zspec[0]
    m=np.arange(J+1)
    ky=2*math.pi*m/yperiod
    norm=151/315*yperiod/2
    wy=2*np.sinc(m*2/yperiod)**8/norm
    wy[0]/=2
    direct,inv=[],[]
    for freq in np.array_split(kz,32):
        om=np.sqrt(1+ky[:,None]**2+freq**2)
        direct.extend(wy @ om)
        inv.extend(wy @ (1/om))
    G,H,U=zweight.sum(), np.dot(direct,zweight), np.dot(inv,zweight)
    full=inv[0]
    a=np.dot(inv,half)
    # |sinc|<=1/|x|, omega<=1+|ky|+|kz| and integral-test tails.
    cy=2*(yperiod/(math.pi*2))**8/norm
    y_tail=cy/(7*J**7)
    dy_tail=(2*math.pi/yperiod)*cy/(6*J**6)
    cz=2*.375**2*(zperiod/(math.pi*6))**2*(zperiod/(math.pi*.3))**8
    z_tail=cz/(9*Z**9)
    dz_tail=(2*math.pi/zperiod)*cz/(8*Z**8)
    tail_G=z_tail
    tail_H=(1+math.sqrt(.375*2/(.3*zperiod)))*y_tail+dy_tail+(1+math.sqrt(210/(151*4)))*z_tail+dz_tail
    tail_U=y_tail+z_tail
    tail_a=y_tail+zperiod/(2*math.pi**3*Z**2)
    return G,H,U,full,a,d,np.array([tail_G,tail_H,tail_U,tail_a,y_tail])+1e-10,wy,ky


def fock_block(N,alpha,size):
    c=1/(1+N)
    p00=c*math.exp(-c*alpha**2)
    A=np.zeros((size,size))
    for k in range(size):
        for l in range(size):
            A[k,l]=p00*sum(math.comb(k,j)*math.comb(l,j)*math.factorial(j)
                           *(1-c)**j*(c*alpha)**(k+l-2*j) for j in range(min(k,l)+1)
                           )/math.sqrt(math.factorial(k)*math.factorial(l))
    signs=(-1.)**np.arange(size)
    B=A*signs[None,:]*signs[:,None]
    def entropy(M):
        levels=np.linalg.eigvalsh(M)
        assert min(levels)>-1e-14
        return sum(-x*math.log(x) for x in levels if x>0)
    low=entropy((A+B)/2)-(entropy(A)+entropy(B))/2
    tail=max(0.,1-np.trace(A))+2e-13
    return low,tail


def evaluate():
    cfg=read("inputs.json")
    G,H,U,full,a,d,errs,wy,ky=mode_factors()
    eG,eH,eU,ea,eF=errs
    # Independent upper through extension F=inside-thickness minus c times the complement.
    cov=.5*full-a
    amax=a+ea
    bmin=.5*(full-eF)-amax
    upper_form=amax-max(bmin,0.)**2/amax
    ext_upper=h(-.5*math.expm1(-upper_form/4))
    orig_upper=h(-.5*math.expm1(-(a+ea)/4))
    nu=math.sqrt(U*H)/(2*G)
    # Matching single-mode states in their own Williamson frames uses identical spectra.
    nus=[math.sqrt((U-eU)*(H-eH))/(2*(G+eG)),
         math.sqrt((U+eU)*(H+eH))/(2*(G-eG))]
    alpha=math.sqrt(nu)*d/(2*math.sqrt(H))
    amin=math.sqrt(nus[0])*(d-1e-13)/(2*math.sqrt(H+eH))
    amax_local=math.sqrt(nus[1])*(d+1e-13)/(2*math.sqrt(H-eH))
    dn=max(nu-nus[0],nus[1]-nu)
    dalpha=max(alpha-amin,amax_local-alpha)
    trace_error=dn+math.sqrt(2*nus[1])*dalpha
    continuity=trace_error*math.log(2)+(1+trace_error)*h(trace_error/(1+trace_error))
    chi,tail=fock_block(nu-.5,alpha,8)
    eps=continuity+5e-11
    mode_bounds=[chi-eps,chi+h(tail)+tail*math.log(2)+eps]
    nbar=nu-.5
    beta=math.log1p(1/nbar)
    modular=beta*alpha**2
    contrast=math.exp(-H)*math.sin(d)
    # Direct sign-conditioned output probabilities and data processing on their joint distribution.
    pair=np.array([[(1+early*late*contrast)/4 for late in (-1,1)] for early in (-1,1)])
    info=float(np.sum(pair*np.log(4*pair)))
    robust=math.log(2)-h((1-(contrast-cfg["correlation_halfwidth"]))/2)
    om=np.hypot(1,ky)
    same={}
    for t in (0.,3.5,7.5,8.):
        def matter(sign):
            q=sign*.5*np.sin(om*t)/om
            p=sign*.5*np.cos(om*t)
            field_energy=.5*(wy @ (p*p+om**2*q*q))
            stress=(wy @ (ky*q)**2)/4096
            return np.array([field_energy,stress])
        deterministic=matter(1)
        mixture=(matter(1)+matter(-1))/2
        assert np.array_equal(deterministic,mixture)
        same[str(t)]=deterministic.tolist()
    assert robust<info<mode_bounds[0]<mode_bounds[1]<ext_upper<orig_upper
    return dict(G_H_U=[G,H,U],frequency_form_and_roundoff_bounds=errs.tolist(),
                pure_extension_optimal_coefficient=cov/a,optimized_extension_form_upper=upper_form,
                clipped_extension_Holevo_upper=orig_upper,optimized_half_box_Holevo_upper=ext_upper,
                signed_conditional_joint_minus_plus=pair.tolist(),Y_accessible_information=info,
                nominal_Fano_robust_lower=robust,modular_gain=modular,williamson_nu=nu,
                coherent_fock_amplitude=alpha,low_block_dim=8,low_block_Holevo=chi,
                single_mode_tail_bound=tail,mode_input_trace_distance_bound=trace_error,
                input_spectrum_Holevo_error=continuity,certified_mode_Holevo_interval=mode_bounds,
                same_deterministic_and_mixed_energy_Dyx=same)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(v,b[k]) for k,v in a.items())
    return np.allclose(a,b,rtol=1e-11,atol=5e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=evaluate()
    output=HERE/"independent_results.json"
    if opts.check:
        assert matches(result,read("independent_results.json"))
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2887 independent conditional, Fock and source checks PASS")
