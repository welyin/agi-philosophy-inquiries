"""Two-width static force calibration, mass transfer and a weak Klein-Gordon check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermeval


OUT=Path(__file__).with_name("independent_results.json")
C=8.
K=.65
MODES=np.arange(-3,4)
WAVE=K*MODES
M1,M2=1.,2.2
S1,S2,S3=.60,.90,1.10
NGRID=17
CENTERS=2*np.pi*np.arange(NGRID)/(K*NGRID)
READ_CENTER=.37
EPS=1e-7


def real_series(const,amps,phases):
    pos=np.array(amps)*np.exp(1j*np.array(phases))/2
    return np.r_[pos[::-1].conj(),const,pos]


LAPSE=real_series(.00021,[.00057,.00074,.00023],[.20,-.49,1.01])
LENGTH=real_series(-.004,[.036,.049,.024],[-.71,.36,.79])


def gaussian(order):
    x,w=np.polynomial.hermite.hermgauss(order)
    return np.sqrt(2.)*x,w/np.sqrt(np.pi)


def he(n,z):
    c=np.zeros(n+1); c[n]=1.
    return hermeval(z,c)


def fb(m,n,l):
    return -m*C**2*n+WAVE**2*l/(4*m),(l-n/2)/m


def coordinate_read(m,width,center,level,scalar,momentum,order=72):
    z,w=gaussian(order)
    y=center+width*z
    waves=np.exp(1j*y[:,None]*WAVE)
    f=waves@scalar
    b=waves@momentum
    hv=he(level,z)
    hd=level*he(level-1,z) if level else 0.
    integrand=(f*hv+b*(-z/2)*(hd-z*hv/2)/width**2)/np.sqrt(math.factorial(level))
    value=np.dot(w,integrand)
    assert abs(value.imag)<1e-13
    return value.real


def scan(s):
    f,b=fb(M1,LAPSE,LENGTH)
    return np.array([coordinate_read(M1,s,d,0,f,b) for d in CENTERS])


def reconstruct(scan1,scan2):
    transform=np.exp(-1j*WAVE[:,None]*CENTERS)/NGRID
    r1=np.exp(.5*S1**2*WAVE**2)*(transform@scan1)
    r2=np.exp(.5*S2**2*WAVE**2)*(transform@scan2)
    b=(r1-r2)/(.25/S1**2-.25/S2**2)
    f=r1-(.25/S1**2-.25*WAVE**2)*b
    # l=m*b+n/2. The distinction between n and f/m matters at nonzero k.
    n=(f-WAVE**2*b/4)/(-M1*C**2+WAVE**2/(8*M1))
    l=M1*b+n/2
    return f,b,n,l


def kg_coefficients(m,s,level,order=72):
    z,w=gaussian(order)
    std=1/(2*s)
    coeff=[]
    for k in WAVE:
        p=std*z-k/2
        pp=p+k
        e=np.hypot(m*C*C,C*p)
        ep=np.hypot(m*C*C,C*pp)
        spatial=C*C*(p+pp)**2/(2*(ep+e))
        lapse=-(2*m*m*C**4/(ep+e)+spatial)
        factor=np.exp(-k*k/(8*std*std))*(-1j)**level/np.sqrt(math.factorial(level))
        kernel=w*he(level,p/std)*factor
        coeff.append([kernel@lapse,kernel@spatial])
    return np.array(coeff)


def relativistic(m,s,d,level,order=72,n=LAPSE,l=LENGTH):
    kc=kg_coefficients(m,s,level,order)
    result=np.exp(1j*d*WAVE)@(kc[:,0]*n+kc[:,1]*l)
    assert abs(result.imag)<1e-13
    return result.real


def run():
    a1,a2=scan(S1),scan(S2)
    f1,b1,n,l=reconstruct(a1,a2)
    np.testing.assert_allclose(n,LAPSE,atol=2e-15)
    np.testing.assert_allclose(l,LENGTH,atol=2e-15)
    noise1=EPS*np.sin(1.+np.arange(NGRID)*1.7)
    noise2=EPS*np.cos(.32+np.arange(NGRID)*2.1)
    _,_,nnoise,lnoise=reconstruct(a1+noise1,a2+noise2)
    f,b=fb(M2,LAPSE,LENGTH)
    # A species-specific analytic change invisible to the entire second static scan at S3.
    db=real_series(0,[0,.04,0],[0,.23,0])
    df=-(.25/S3**2-WAVE**2/4)*db
    blank_error=max(abs(coordinate_read(M2,S3,d,0,df,db)) for d in CENTERS)
    assert blank_error<1e-15
    k1=kg_coefficients(M1,S1,0)
    k2=kg_coefficients(M1,S2,0)
    scan_kg=np.array([[relativistic(M1,s,d,0) for d in CENTERS] for s in [S1,S2]])
    coefficients=scan_kg@np.exp(-1j*CENTERS[:,None]*WAVE)/NGRID
    raw=np.array([np.linalg.solve(np.stack([k1[i],k2[i]]),coefficients[:,i])
                  for i in range(len(WAVE))])
    nk,lk=raw.T
    np.testing.assert_allclose(nk,LAPSE,atol=3e-14)
    np.testing.assert_allclose(lk,LENGTH,atol=3e-14)
    _,_,n_nr_on_kg,l_nr_on_kg=reconstruct(*scan_kg)
    outputs={}
    for level in [0,1,2,4]:
        def predict(n,l):
            return coordinate_read(M2,S3,READ_CENTER,level,*fb(M2,n,l))
        weights=[]
        for i in range(2*NGRID):
            impulses=np.zeros(2*NGRID); impulses[i]=1
            _,_,ni,li=reconstruct(impulses[:NGRID],impulses[NGRID:])
            weights.append(predict(ni,li))
        clean=predict(n,l); noisy=predict(nnoise,lnoise)
        exact=coordinate_read(M2,S3,READ_CENTER,level,f,b,96)
        competing=coordinate_read(M2,S3,READ_CENTER,level,f+df,b+db,96)
        uncertainty=EPS*np.sum(abs(np.array(weights)))+2e-14
        np.testing.assert_allclose(clean,exact,atol=2e-14)
        assert abs(noisy-exact)<uncertainty
        kg=relativistic(M2,S3,READ_CENTER,level)
        np.testing.assert_allclose(kg,relativistic(M2,S3,READ_CENTER,level,96),atol=1e-12)
        predicted_kg=relativistic(M2,S3,READ_CENTER,level,n=nk,l=lk)
        np.testing.assert_allclose(predicted_kg,kg,atol=3e-14)
        outputs[str(level)]=dict(common_noiseless=clean,common_noisy=noisy,
            static_read_hard_error_propagated=uncertainty,
            scaling_entire_scalar_as_mass=coordinate_read(M2,S3,READ_CENTER,level,
                M2/M1*f1,M1/M2*b1),species_specific_competitor=competing,
            exact_KG_vertex_same_prepared_envelopes=kg,KG_minus_retained_NR=kg-exact,
            KG_holdout_from_first_material_KG_scans=predicted_kg,
            NR_analysis_if_first_data_follow_exact_KG=predict(n_nr_on_kg,l_nr_on_kg))
    return dict(c=C,hbar=1.,masses=[M1,M2],widths=[S1,S2,S3],k_unit=K,
        spatial_mode_indices=MODES.tolist(),scan_centers=CENTERS.tolist(),point_noise=EPS,
        holdout_center=READ_CENTER,scan1=a1.tolist(),scan2=a2.tolist(),exact_KG_scans=scan_kg.tolist(),
        competitor_ground_scan_max_change=blank_error,
        max_registered_hbar_k_over_m1c=max(abs(WAVE))/(M1*C),outputs=outputs)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        np.testing.assert_allclose(a,b,atol=4e-13,rtol=2e-11)
    else:
        np.testing.assert_allclose(a,b,atol=4e-13,rtol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare(result,json.loads(OUT.read_text(encoding="utf-8")))
        print("3650 independent check OK")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
