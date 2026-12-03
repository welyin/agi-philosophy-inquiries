"""A physical antisymmetric vertex, three material singlets, and equal flux delivery."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def complex_pair(z):
    return [round(float(x), 11)+0. for x in (z.real, z.imag)]


def materials(cfg):
    old=runpy.run_path(str(HERE/cfg["matter_source"]))
    birth, vertex, full, _=old["original_objects"]()
    singlet=(birth@np.array([0.,1.])).reshape(2,2)
    colour=np.einsum("xiujv,uv->xij",vertex.reshape(3,3,2,3,2),singlet).reshape(3,9)
    anti=old["alternating"](2)
    np.testing.assert_allclose(colour.conj().T@colour,anti,atol=1e-13)
    vol=np.zeros((3,3,3))
    for p in itertools.permutations(range(3)):
        vol[p]=old["parity"](p)/math.sqrt(6)
    volume=vol.reshape(-1)
    mat=old["alternating"](3)@np.eye(27)/math.sqrt(27)
    np.testing.assert_allclose(mat,np.outer(volume,volume)/math.sqrt(27),atol=1e-13)
    target=np.eye(3).reshape(-1)/math.sqrt(3)
    delivered=np.kron(colour,np.eye(3))@volume
    assert np.isclose(abs(np.vdot(target,delivered))**2,1.)
    # Both spectator-spin basis columns survive; linearity covers any old reference.
    back=[]
    for spin in np.eye(2):
        triple=np.einsum("ijk,uv,w->iujvkw",vol,singlet,spin).reshape(-1)
        rec=full@triple
        assert np.allclose(rec,np.kron(delivered,spin))
        assert np.allclose(full.T@rec,triple)
        back.append(rec)
    assert np.allclose(np.array(back).conj()@np.array(back).T,np.eye(2))
    return colour,vol.reshape(-1),target


def readings(a,b,c,v,volume,meson):
    wedge=v@np.kron(a,b)@v.conj().T
    u=np.trace(c.conj().T@wedge)/3
    ac=np.vdot(meson,np.kron(a,c)@meson)
    bc=np.vdot(meson,np.kron(b,c)@meson)
    triple=np.kron(np.kron(b,b),b)
    bbb=np.vdot(volume,triple@volume)
    assert np.isclose(bbb,np.linalg.det(b))
    assert np.isclose(np.trace(b.T@wedge)/3,bbb*np.trace(b.conj().T@a)/3)
    # Each trial has both groups. Either ac moves forward or bbb backward.
    # When their directions are eigenlines the comparison is a unit phase.
    joint=ac*bbb
    return bc,ac,bbb,u,joint


def field(cfg):
    econ=json.loads((HERE/cfg["field_source"]).read_bytes())
    reserve=econ["reserve_energy_per_link"]
    price=econ["electric_energy_unit"]
    def wind(n, transfers):
        f=[n]*3
        bank=[reserve-price*n*n]*3
        initial=sum(bank)
        peak=max(map(abs,f))
        for charge, direction in transfers:
            site=0
            for _ in range(3):
                nxt=(site+direction)%3
                edge=site if direction==1 else nxt
                old=f[edge]
                f[edge]+=charge*direction
                bank[edge]-=price*(f[edge]**2-old**2)
                assert min(bank)>=0
                peak=max(peak,max(map(abs,f)))
                matter=[charge*(int(i==nxt)-int(i==0)) for i in range(3)]
                assert [f[i-1]-f[i] for i in range(3)]==matter
                site=nxt
        assert len(set(f))==1 and all(b+price*x*x==reserve for b,x in zip(bank,f))
        return {"final_flux":f[0],"peak_abs_flux":peak,"field_energy_gain":initial-sum(bank)}
    rows={}
    for n in cfg["dynamic_initial_fluxes"]:
        ac=wind(n,[(2,1),(1,1)])
        rev=wind(n,[(-1,-1)]*3)
        bc=wind(n,[(-1,1),(1,1)])
        assert ac["final_flux"]==rev["final_flux"]==n+3
        assert ac["field_energy_gain"]==rev["field_energy_gain"] and bc["final_flux"]==n
        rows[str(n)]={"ac_forward":ac,"bbb_backward":rev,"bc_forward":bc}
    return rows


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    vertex,vol,mes=materials(cfg)
    ran=np.random.default_rng(1925)
    def unitary():
        return np.linalg.qr(ran.normal(size=(3,3))+1j*ran.normal(size=(3,3)))[0]
    for _ in range(16):
        a,b,c=unitary(),unitary(),unitary()
        bc,ac,t,u,_=readings(a,b,c,vertex,vol,mes)
        assert abs(ac*t-1)<=2*math.sqrt(2*max(0,1-bc.real))+math.sqrt(2*max(0,1-u.real))+1e-12
    z=np.exp(1j*math.pi*cfg["em_angle_over_pi"])
    omega=np.exp(2j*math.pi/3)
    s=np.diag([1.,omega,omega**2])
    b=s/z
    cases={}
    for beta in cfg["extra_phase_over_pi"]:
        k=np.exp(1j*math.pi*beta)
        a,c=k*z**2*s,k*z*s.conj()
        assert all(abs(np.trace(h))<1e-12 for h in (a,b,c))
        assert np.linalg.norm(vertex@np.kron(a,b)-c@vertex)<1e-12
        bc,ac,t,u,joint=readings(a,b,c,vertex,vol,mes)
        assert abs(ac*t-bc**2)<1e-12
        p_plus=max(0.,min(1.,float(1+joint.real)/2))
        cases[str(beta)]={"bc":complex_pair(bc),"ac":complex_pair(ac),"bbb":complex_pair(t),
                          "vertex_order_visibility":complex_pair(u),"joint_real_plus":round(p_plus,10),
                          "joint_plus_per_initial_six_pair_batch":round(p_plus/729,12)}
    eps_b,eps_v=cfg["example_upper_bounds_on_complex_visibility_deficit"]
    return {"round":1925,"one_volume_preparation":1/27,"two_volume_preparation":1/729,
            "fixed_background_cases":cases,"finite_bank":field(cfg),
            "holdout_modulus_error_limit":round(2*math.sqrt(2*eps_b)+math.sqrt(2*eps_v),10)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    wire=(json.dumps(calculate(),sort_keys=True,indent=2)+"\n").encode()
    file=HERE/"results.json"
    if args.check:
        if wire!=file.read_bytes():
            raise SystemExit("comparison failed")
    else:
        file.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])
