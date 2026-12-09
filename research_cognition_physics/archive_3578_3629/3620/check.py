"""A rotating four-orbital texture, with explicit quantum recoil in the lab basis."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(4)
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]])
Z2 = np.diag([1,-1])
BETA = np.kron(Z2,np.eye(2))
AX = np.kron(X,X)
AY = np.kron(X,Y)
ROT = AY@BETA
Z = 1j*ROT
CHARGE = (EYE+Z)/2
SECTOR = -AX@Z
FLIP = BETA@np.kron(np.eye(2),X)
QUAD = 1j*FLIP@SECTOR


def rotor(p,cfg):
    return p**2/(2*cfg["shaft_inertia"])


def frame(phi):
    return np.cos(phi/2)*EYE+np.sin(phi/2)*ROT


def reduced(cfg,ell,tracked,time,point=False):
    count = cfg["sites"]
    r = cfg["onsite_strength"]
    delta = 2*np.pi*cfg["winding"]/count
    k = 2*np.pi*np.arange(count)/count
    envelope = 1 if point else (1+np.exp(1j*(cfg["two_site_body_phase"]-k)))/np.sqrt(2)
    u = np.sin(k)*(1 if tracked else np.cos(delta/2))
    mu = np.zeros_like(k) if tracked else np.sin(delta/2)*np.cos(k)
    h0,h1 = rotor(ell,cfg),rotor(ell-1,cfg)
    d,center = (h0-h1)/2,(h0+h1)/2
    amp = []
    bands = []
    for s in (1,-1):
        v = s*u+d
        om = np.hypot(v,r)
        factor = envelope*np.exp(-1j*time*(center+s*mu))
        a = np.fft.ifft(factor*(np.cos(om*time)-1j*v*np.sin(om*time)/om))
        b = np.fft.ifft(-1j*r*factor*np.sin(om*time)/om)
        amp.append(np.column_stack((a,b)))
        bands.append(np.column_stack((center+s*mu-om,center+s*mu+om)))
    amp = np.asarray(amp)
    p = np.sum(abs(amp)**2,axis=0)/2
    fringe = np.sum(amp[0].conj()*amp[1],axis=1)
    return p,fringe,np.asarray(bands)


def build_lab(cfg,ell,tracked):
    count = cfg["sites"]
    delta=2*np.pi*cfg["winding"]/count
    assert cfg["winding"]%2 == 0
    # At each site use the lab cargo charge basis. Its n=0,1 blocks
    # carry distinct actual shaft momentum ell, ell-1, respectively.
    charge,vec = np.linalg.eigh(CHARGE)
    charge = np.rint(charge).astype(int)
    P = ell-charge
    h = np.zeros((4*count,4*count),complex)
    onsite_h = np.zeros_like(h)
    for j in range(count):
        neighbor=(j+1)%count
        left,right = slice(4*j,4*j+4),slice(4*neighbor,4*neighbor+4)
        fj,fk = frame(delta*j),frame(delta*neighbor)
        onsite = vec.conj().T@fj@BETA@fj.conj().T@vec
        onsite_h[left,left] = cfg["onsite_strength"]*onsite
        h[left,left] = onsite_h[left,left]+np.diag(rotor(P,cfg))
        bond = fj@AX@fk.conj().T if tracked else AX
        h[left,right] = vec.conj().T@bond@vec/(2j)
        h[right,left] = h[left,right].conj().T
    # Each charge-raising onsite matrix element automatically lowers the
    # shaft momentum one unit. The extra charge-degenerate component is kept.
    initproj = vec.conj().T@((EYE-CHARGE)@(EYE+FLIP)/2)@vec
    eig,st = np.linalg.eigh(initproj)
    np.testing.assert_allclose(eig,[0,0,0,1],atol=1e-14)
    psi = np.zeros(4*count,complex)
    psi[:4] = st[:,-1]/np.sqrt(2)
    psi[4:8] = st[:,-1]*np.exp(1j*(cfg["two_site_body_phase"]+delta/2))/np.sqrt(2)
    val,vectors = np.linalg.eigh(h)
    rotor_h=np.diag(np.tile(rotor(P,cfg),count))
    angular=np.tile(P,count)
    torque=1j*h*(angular[None,:]-angular[:,None])
    return (val,vectors,vectors.conj().T@psi,charge,vec.conj().T@FLIP@vec,
            vec.conj().T@QUAD@vec,onsite_h,h-rotor_h-onsite_h,torque)


def row(p,fringe):
    population = p.sum()
    cf = fringe/population
    if abs(cf.imag)<1e-14:
        cf = complex(cf.real,0)
    return dict(receiver_probability=population, recoil_minus_one_given_receipt=p[1]/population,
                X_given_receipt=cf.real,Y_given_receipt=cf.imag,
                fringe_phase=np.angle(cf),fringe_visibility=abs(cf))


def case(cfg,ell,tracked):
    eig,v,c0,charge,xop,yop,onsite_h,hop_h,torque = build_lab(cfg,ell,tracked)
    diff = rotor(ell-1,cfg)-rotor(ell,cfg)
    rows = {}
    spectral_error=0.
    for t in cfg["times"]:
        p,fringe,band = reduced(cfg,ell,tracked,t)
        spectral_error=np.max(abs(np.sort(band.ravel())-eig))
        assert spectral_error<3e-13
        psi = (v@(np.exp(-1j*t*eig)*c0)).reshape(-1,4)
        direct = np.column_stack([np.sum(abs(psi[:,charge==n])**2,axis=1) for n in (0,1)])
        fx = np.einsum("ji,il,jl->j",psi.conj(),xop,psi)
        fy = np.einsum("ji,il,jl->j",psi.conj(),yop,psi)
        np.testing.assert_allclose(direct,p,atol=2e-13)
        np.testing.assert_allclose(fx+1j*fy,fringe,atol=2e-13)
        p1=p[:,1].sum()
        state=psi.ravel()
        onsite,hop,torque_rate=[np.vdot(state,op@state).real for op in (onsite_h,hop_h,torque)]
        np.testing.assert_allclose(onsite+hop+diff*p1,0,atol=3e-13)
        rows[str(t)]=dict(probability_rotor_lost_one=p1,rotor_angular_change=-p1,
                          shaft_kinetic_change=diff*p1,local_exchange_energy=onsite,
                          transport_energy=hop,shaft_torque=torque_rate,conditional={
                              str(j):row(p[j],fringe[j]) for j in cfg["receiver_sites"]})
    nodes,w=np.polynomial.legendre.leggauss(cfg["window_nodes"])
    avgp=np.zeros_like(p)
    avgf=np.zeros_like(fringe)
    for node,weight in zip(nodes,w):
        tt=cfg["window_center"]+cfg["window_half_width"]*node
        pp,ff,_=reduced(cfg,ell,tracked,tt)
        avgp+=weight*pp/2
        avgf+=weight*ff/2
    point_p,point_f,_=reduced(cfg,ell,tracked,cfg["window_center"],point=True)
    parity=np.where(np.arange(cfg["sites"])%2==0,1,-1)
    np.testing.assert_allclose(point_f,parity*point_p.sum(axis=1),atol=1e-14)
    return dict(ell=ell,tracked=bool(tracked),shaft_energies_n0_n1=[rotor(ell,cfg),rotor(ell-1,cfg)],
                held_out_mode_energies=band[:,cfg["held_out_mode"],:].tolist(),
                lab_spectrum_max_error=spectral_error,timed=rows,
                point_source_fringe_parity_max_error=np.max(abs(point_f-parity*point_p.sum(axis=1))),
                uniform_gate_average={str(j):row(avgp[j],avgf[j]) for j in cfg["receiver_sites"]})


def compute(cfg):
    return dict(cases=[case(cfg,ell,tr) for ell in cfg["total_angular_momenta"] for tr in (False,True)])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=5e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3620 OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
