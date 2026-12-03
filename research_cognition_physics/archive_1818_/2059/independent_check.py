"""One old mediator, two mirrored ballast modules, and a reciprocal external source."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent/"2058/check.py"))
GAP = OLD["GAP"]
G0 = OLD["points"]()[0]
EYE = np.eye(5)
SHAPE = np.diag([0.,0.,1.,-1.,0.])
LENGTH, OFFSET, C = 1., .5, 5.


def close(x,y,atol=3e-11):
    np.testing.assert_allclose(x,y,atol=atol,rtol=2e-11)


def axes(radial, first):
    x,y,z=np.eye(3)
    off,transverse=(z,y) if first else (y,z)
    arm=x if radial else transverse
    return [s*OFFSET*off + t*LENGTH*arm for s in (-1,1) for t in (-1,1)]


def external(r):
    source=np.array([-r,0.,0.])
    energies, forces=[],[]
    for long1,long2 in ((True,False),(True,True),(False,False)):
        pos=np.array(axes(long1,True)+axes(long2,False))
        assert len(np.unique(pos,axis=0))==8
        close(pos.mean(axis=0),np.zeros(3))
        vec=pos-source
        norm=np.linalg.norm(vec,axis=1)
        applied=-C*vec/norm[:,None]**3
        close(applied.sum(axis=0)[1:],0)
        close(np.cross(pos,applied).sum(axis=0),0)
        energies.append(-C*sum(1/norm))
        forces.append(applied[:,0].sum())
    center,plus,minus=energies
    close(plus+minus,2*center)
    force_center,force_plus,force_minus=forces
    close(force_plus+force_minus,2*force_center)
    return center,plus-center,force_center,force_center-force_plus


def material():
    ops,p,ready=OLD["read_source"]()
    full=GAP*np.kron(np.diag([0,1,1,1,1]),np.eye(9))+G0*OLD["arm_coupling"](ops)
    phi=np.eye(3).reshape(-1)/math.sqrt(3)
    chi=np.diag(np.exp(2j*np.pi*np.arange(3)/3)).reshape(-1)/math.sqrt(3)
    result=[]
    for vec in (phi,chi):
        iso=np.kron(EYE,vec[:,None])
        h=iso.conj().T @ full @ iso
        close(full@iso,iso@h)
        result.append(h.real)
    return result,ready


def ground(h,tide):
    e,v=np.linalg.eigh(h+tide*SHAPE)
    return e[0],v[:,0]


def spectrum(h):
    energies,modes=np.linalg.eigh(h)
    g=modes[:,0]
    dark=modes[:,np.isclose(energies,GAP)]
    density=SHAPE@g
    strength=float(np.linalg.norm(dark.T@density)**2)
    close(np.vdot(g,density),0)
    close(strength,np.vdot(density,density))
    after=np.exp(-.5j*np.pi*SHAPE.diagonal())*g
    clicks=float(np.linalg.norm(dark.T@after)**2)
    close(clicks,1.5*strength)
    gap=GAP-energies[0]
    return gap,strength,clicks,2*strength/gap


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return round(float(x),12)
    return x


def run():
    (hs,ho),ready=material()
    gap,strength,click,alpha=spectrum(hs)
    _,so,co,ao=spectrum(ho)
    close([so,co,ao],0)
    density=np.array([0,0,1,-1,0])
    rows={}
    for r in (8.,10.,12.):
        common,h,common_force,hprime=external(r)
        e0=ground(hs,0)[0]
        e,vec=ground(hs,h)
        e8,v8=ground(ho,h)
        close(e8,ground(ho,0)[0])
        close(np.vdot(v8,SHAPE@v8),0)
        force=-hprime*np.vdot(vec,SHAPE@vec)
        dh=1e-4
        fin=(ground(hs,external(r-dh)[1])[0]-ground(hs,external(r+dh)[1])[0])/(2*dh)
        close(fin,force,atol=2e-10)
        # Independently eliminate the four arm amplitudes and differentiate.
        denom=e-GAP-h*density[1:]
        close(G0**2*sum(1/denom),e)
        derivative=G0**2*sum(density[1:]/denom**2)/(1+G0**2*sum(1/denom**2))
        close(-hprime*derivative,force)
        rows[str(int(r))]={"shape_field_E0":h,"shape_field_derivative":hprime,
            "common_ballast_force":common_force,"singlet_energy_shift_E0":e-e0,
            "point_source_recoil_excess":-force,"singlet_extra_force_E0_over_L0":force,
            "spectral_linear_response_force":alpha*h*hprime,
            "fractional_linear_error":abs(alpha*h*hprime/force-1)}
    # Signed work done by the field on the probe when moved from 8 to 12.
    def extra_force(r):
        _,v,_,vp=external(r)
        _,state=ground(hs,v)
        return -vp*np.vdot(state,SHAPE@state)
    x,w=np.polynomial.legendre.leggauss(18)
    work=float(2*sum(wi*extra_force(10+2*xi) for xi,wi in zip(x,w)))
    close(work,rows["8"]["singlet_energy_shift_E0"]-rows["12"]["singlet_energy_shift_E0"])
    edge_sample = .002
    return clean({"old_ready_sector_prob":ready,"old_held_internal_distance_L0":1,
        "ballast_point_count":8,"GMm_over_E0L0":C,"ell_over_L0":LENGTH,"b_over_L0":OFFSET,
        "singlet_line_gap_E0":gap,"singlet_line_strength_and_Q_variance":strength,
        "quarter_impulse_dark_energy_probability":click,"static_alpha_times_E0":alpha,
        "octet1_dark_source_strength":so,"octet1_static_alpha":ao,
        "zero_extra_force_flat_fixture":0,"blind_external_radii":rows,
        "field_on_testbody_excess_work_8_to_12_E0":work,
        "conditional_bound_extra_alpha_E0_if_residual_strength_0.002_gap_at_least_2_E0":edge_sample})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        if path.read_bytes().replace(b"\r\n",b"\n")!=raw: raise SystemExit("tidal spectrum and recoil differ")
    else: path.write_bytes(raw)
    print("2059 independent tidal response",hashlib.sha256(raw).hexdigest()[:12])
