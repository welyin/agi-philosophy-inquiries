"""Closed three-position support and two mirror textures; one quantum, hbar=1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
TAU = .12
GAP = 2.4
PIN = .12
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])
I2 = np.eye(2)
ANGLES = 2*np.pi*np.arange(3)/3
M = np.array([-1.,0.,1.])
FOURIER = np.exp(1j*ANGLES[:,None]*M)/np.sqrt(3)
L = (FOURIER*M)@FOURIER.conj().T
INERTIA = 1/(6*TAU)
KIN = (FOURIER*(M**2/(2*INERTIA)))@FOURIER.conj().T
V = np.diag(PIN*(1-np.cos(ANGLES)))
POS = np.diag([0.,1.,-1.])


def profile(q, eta, base):
    sine, cosine = np.sqrt(2/3), 1/np.sqrt(3)
    axis = sine*(np.cos(q)*X+eta*np.sin(q)*Y)+cosine*Z
    derivative = sine*(-np.sin(q)*X+eta*np.cos(q)*Y)
    gap = base*(1+.07*np.sin(3*q))
    gap_prime = .21*base*np.cos(3*q)
    h = gap*(I2-axis)/2
    force = gap*derivative/2-gap_prime*(I2-axis)/2
    ground = np.array([np.sqrt((1+cosine)/2),
                       np.exp(eta*1j*q)*np.sqrt((1-cosine)/2)])
    return h,force,ground


def spectral_lines(q,eta,beta):
    h,force,_ = profile(q,eta,GAP)
    energy,basis = np.linalg.eigh(h)
    weights = np.exp(-beta*energy)
    weights /= weights.sum()
    f = basis.conj().T@force@basis
    # Weights of the raw unsymmetrized force correlator at gap -,0,+.
    return [weights[1]*abs(f[0,1])**2,
            np.sum(weights*abs(np.diag(f))**2),weights[0]*abs(f[0,1])**2]


def powers(h,initial,observable,order=7):
    terms = [initial]
    for n in range(1,order+1):
        terms.append(-1j*(h@terms[-1])/n)
    return np.array([sum(np.vdot(terms[j],observable@terms[n-j])
                          for j in range(n+1)).real for n in range(order+1)])


def state(energy,vectors,initial,t):
    return vectors@(np.exp(-1j*t*energy)*(vectors.conj().T@initial))


def expect(psi,a):
    return float(np.vdot(psi,a@psi).real)


def integral(energy,vectors,initial,op,t):
    weights=vectors.conj().T@initial
    delta=energy[:,None]-energy[None,:]
    kernel=t*np.exp(.5j*t*delta)*np.sinc(.5*t*delta/np.pi)
    return float(np.sum(weights.conj()[:,None]*weights[None,:]*
                        (vectors.conj().T@op@vectors)*kernel).real)


def model(eta,gap):
    exchange=np.zeros((6,6),complex)
    embed=np.zeros((6,3),complex)
    for j,q in enumerate(ANGLES):
        h,_,ground=profile(q,eta,gap)
        sl=slice(2*j,2*j+2)
        exchange[sl,sl]=h
        embed[sl,j]=ground
    kin,pin,mom,asym=[np.kron(op,I2) for op in [KIN,V,L,POS]]
    full=kin+pin+exchange
    initial=embed[:,0]
    hlow=embed.conj().T@full@embed
    ground_vectors=[embed[2*j:2*j+2,j] for j in range(3)]
    bargmann=np.prod([np.vdot(g,ground_vectors[(j+1)%3])
                      for j,g in enumerate(ground_vectors)])
    np.testing.assert_allclose(bargmann,(1+1j*eta)/4,atol=2e-15)
    energy,basis=np.linalg.eigh(full)
    low,vec=np.linalg.eigh(hlow)
    series=powers(full,initial,asym)
    projected_series=powers(hlow,np.eye(3)[:,0],POS)
    np.testing.assert_allclose(series[:5],0,atol=1e-14)
    np.testing.assert_allclose(projected_series[3],-eta*TAU**3/2,atol=1e-14)
    np.testing.assert_allclose(series[5],-eta*TAU**3*gap**2/24,atol=2e-12)
    init_k=expect(initial,kin)
    rows={}
    for t in [3.,7.,11.]:
        psi=state(energy,basis,initial,t)
        p=np.sum(abs(psi.reshape(3,2))**2,axis=1)
        ep=expect(psi,exchange)
        ek=expect(psi,kin)-init_k
        ev=expect(psi,pin)
        impulse_h=integral(energy,basis,initial,1j*(exchange@mom-mom@exchange),t)
        impulse_v=integral(energy,basis,initial,1j*(pin@mom-mom@pin),t)
        np.testing.assert_allclose(ek+ev+ep,0,atol=1e-13)
        ell=expect(psi,mom)
        np.testing.assert_allclose(ell,impulse_h+impulse_v,atol=2e-13)
        projected=state(low,vec,np.eye(3)[:,0],t)
        rows[str(t)]={"P_positions":p.tolist(),"right_minus_left":p[1]-p[2],
                    "projected_right_minus_left":expect(projected,POS),
                    "mean_L":ell,"exchange_impulse":impulse_h,"pin_impulse":impulse_v,
                    "delta_kin_energy":ek,"delta_pin_energy":ev,"delta_matter_energy":ep,
                    "matter_excited_weight":ep/gap,
                    "plus_minus_timing_halfwidth_0.5_mean":
                    integral(energy,basis,initial,asym,t+.5)-
                    integral(energy,basis,initial,asym,t-.5)}
    return full,{"spectrum":energy.tolist(),"bargmann":[bargmann.real,bargmann.imag],
        "full_series_right_minus_left":series.tolist(),
        "projected_t3_coefficient":projected_series[3],"time":rows}


def run():
    static={}
    for q in [.27,.82]:
        for beta in [.4,1.7]:
            a=spectral_lines(q,1,beta)
            np.testing.assert_allclose(a,spectral_lines(q,-1,beta),atol=1e-14)
            static[f"q{q}_beta{beta}"]=a
    rows={}
    for gap in [2.4,9.6,38.4]:
        ha,positive=model(1,gap)
        hb,negative=model(-1,gap)
        np.testing.assert_allclose(ha.conj(),hb,atol=2e-14)
        # An explicitly nonsymmetric three-site static calibration load.
        load=np.kron(np.diag([.31,-.45,.76]),I2)
        np.testing.assert_allclose(np.linalg.eigvalsh(ha+load),
                                   np.linalg.eigvalsh(hb+load),atol=5e-14)
        for t,a in positive["time"].items():
            b=negative["time"][t]
            for key in ["mean_L","exchange_impulse","pin_impulse","right_minus_left"]:
                np.testing.assert_allclose(a[key],-b[key],atol=2e-12)
        rows[str(gap)]={"plus":positive,"minus":negative}
    return {"units":"hbar=1; q_j=2pi j/3; three-state mechanical momentum -1,0,1",
            "hopping":TAU,"inertia":INERTIA,"symmetric_pin_strength":PIN,
            "raw_clamped_force_line_weights_order_minus_zero_plus":static,
            "experiments":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        np.testing.assert_allclose(a,b,atol=2e-9,rtol=3e-9)
    elif isinstance(a,(int,float)):
        np.testing.assert_allclose(a,b,atol=2e-9,rtol=3e-9)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        compare(result,json.loads(OUT.read_text(encoding="utf-8")))
        print("3643 independent check OK")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
