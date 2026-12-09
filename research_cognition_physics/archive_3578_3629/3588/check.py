"""Scattering from a tuned triangular interface and work on a rhombus hinge."""
import cmath
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def medium(a, height, omega_sq, xi=1.0):
    def weight(r):
        return omega_sq*r*r*math.exp(-r*r)
    wh, w = weight(a), weight(math.hypot(a/2, height))
    s = 2*wh*w+w*w
    gain2 = 2*xi*xi*s
    return dict(a=a, height=height, wh=wh, w=w, S=s, gain2=gain2,
                norm_mass=wh/gain2, diag_pair=2*wh/w,
                K=2*w, beta=a*a*(wh+w/2), Gnn=2*w*height**2,
                V=gain2*(1/wh+2/w))


def continuum(l, r, p):
    def admittance(m):
        return math.sqrt(m["K"]*(1-m["beta"]*p*p))/m["a"]
    y = admittance(r)/admittance(l)
    s = r["S"]/l["S"]
    rn, rf = (1-y)/(1+y), (s-y)/(s+y)
    return dict(y=y, s=s, r_node=rn, r_face=rf,
                T_node=1-rn*rn, T_face=1-rf*rf)


def scatter(l, r, p, omega, face):
    x = p*omega*l["a"]
    c = math.cos(x/2)
    if face:
        def port(m):
            b = m["diag_pair"]*c
            d = 1+m["diag_pair"]-m["norm_mass"]*omega**2
            k = math.acos((d*d-1-b*b)/(2*b))
            return k, (1+b*cmath.exp(-1j*k))/d
        kl,zl = port(l)
        kr,zr = port(r)
        refl = (zr-zl)/(zl.conjugate()-zr)
        ratio = zr.imag/zl.imag
        face_phase = cmath.exp(2j*kl/3)
    else:
        h = 4*l["wh"]*math.sin(x/2)**2
        def angle(m):
            return math.acos((h+2*m["K"]-omega**2)/(2*m["K"]*c))
        kl,kr = angle(l),angle(r)
        boundary = h+l["K"]+r["K"]-omega**2-c*r["K"]*cmath.exp(1j*kr)
        refl = -(boundary-c*l["K"]*cmath.exp(-1j*kl))/(boundary-c*l["K"]*cmath.exp(1j*kl))
        ratio = r["K"]*math.sin(kr)/(l["K"]*math.sin(kl))
        face_phase = 1.
    t_power = ratio*abs(1+refl)**2
    assert abs(t_power+abs(refl)**2-1)<1e-12
    aligned = refl*face_phase
    return dict(k_row=[kl,kr], common_row_r=[aligned.real,aligned.imag],
                R=abs(refl)**2,T=t_power)


def hinge(a, eta, phase, cfg):
    base = a*math.exp(eta)
    m = medium(base, math.sqrt(a*a-(base/2)**2), cfg["omega_scale_squared"])
    w, wh, v = m["w"], m["wh"], m["V"]
    node = 4*w*(1-math.cos(phase))
    face = 2*node/(1+math.sqrt(1-2*node/v))
    dv = 2*(4-w*w/wh**2)*2*wh*(1-base**2)
    force = -(node-face)*dv/(2*math.sqrt(face)*(v-face))
    z = cmath.exp(1j*phase)
    lam = np.sqrt(m["gain2"]/np.array([wh,w,w]))
    B = np.sqrt([wh,w,w])*np.array([0,z-1,z-1])
    C = np.array([[1,-1,1],[-z,1,-1]])*lam
    assert np.linalg.norm(C@B)<1e-13
    H = np.zeros((6,6),complex)
    H[1:4,0], H[4:,1:4] = B,C
    H = H+H.conj().T+cfg["carrier"]*np.eye(6)
    vals,vecs = np.linalg.eigh(H)
    states = []
    for value, section in [(node,slice(0,1)),(face,slice(4,6))]:
        idx = int(np.argmin(abs(vals-cfg["carrier"]-math.sqrt(value))))
        assert abs(vals[idx]-cfg["carrier"]-math.sqrt(value))<1e-12
        assert abs(np.linalg.norm(vecs[section,idx])**2-.5)<1e-10
        states.append(vecs[:,idx])
    return np.sqrt([node,face]), np.array([0.,force]), H, states


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    a = json.loads((HERE/cfg["material_spacing"]).read_bytes())["selected_spacing_in_s"]
    l,r = [medium(a,math.sqrt(3)*a*t/2,cfg["omega_scale_squared"],cfg["xi"])
           for t in cfg["row_stretches"]]
    p = math.sqrt((l["K"]-r["K"])/(l["K"]*l["beta"]-r["K"]*r["beta"]))
    cases = {}
    for name,slowness in [("normal",0.),("node_transparent",p)]:
        low = continuum(l,r,slowness)
        spectra = {str(freq):{tag:scatter(l,r,slowness,freq,isface)
                   for tag,isface in [("node",False),("face",True)]} for freq in cfg["detunings"]}
        cases[name] = dict(p=slowness, continuum=low, spectra=spectra,
            incident_angle_deg=math.degrees(math.asin(slowness*math.sqrt(l["beta"]))))
    assert abs(cases["node_transparent"]["continuum"]["r_node"])<1e-13
    hinges = []
    for phi in cfg["hinge_row_phases"]:
        e,f,_,states = hinge(a,0.,phi,cfg)
        hp = hinge(a,1e-5,phi,cfg)[2]
        hm = hinge(a,-1e-5,phi,cfg)[2]
        hf = np.array([-np.vdot(z,((hp-hm)/2e-5)@z).real for z in states])
        assert np.allclose(hf,f,atol=1e-9)
        final = hinge(a,cfg["hinge_final_log_stretch"],phi,cfg)[0]
        hinges.append(dict(phi=phi, detunings=e.tolist(), carrier_upper_force=f.tolist(),
                           matrix_force=hf.tolist(), adiabatic_probe_work=(final-e).tolist()))
    bound = max(math.sqrt(12*max(l["wh"],l["w"],r["w"])),math.sqrt(2*max(l["V"],r["V"])))
    assert cfg["carrier"]>bound
    return dict(left=l,right=r, spectral_radius_upper_bound=bound, cases=cases, hinge=hinges)


def compare(actual,expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for k in actual:
            compare(actual[k],expected[k])
    elif isinstance(actual,list):
        assert len(actual)==len(expected)
        for x,y in zip(actual,expected):
            compare(x,y)
    else:
        assert math.isclose(actual,expected,rel_tol=2e-8,abs_tol=2e-10), (actual,expected)


if __name__=="__main__":
    result=compute()
    target=HERE/"results.json"
    if sys.argv[1:]==["--check"]:
        compare(result,json.loads(target.read_bytes()))
        print("3588 main checks passed")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
