"""Open Gauss chain with one charge, moving two-position support and a finite flavor window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def sample():
    unit=np.eye(2)
    z=np.diag([1.,-1.])
    sx=np.array([[0.,1.],[1.,0.]])
    support=.22*z-.37*sx
    bare=np.kron(np.eye(3),support)
    bonds=[.8*(unit+.4*z),.58*(unit-.25*z)]
    # Physical Gauss states for a negative immobile charge at site 1.
    fluxes=np.array([[1,0],[0,0],[0,-1]])
    for x,fields in enumerate(fluxes):
        charge=np.eye(3,dtype=int)[x]-np.array([0,1,0])
        assert np.array_equal(np.diff(np.r_[0,fields,0]),charge)
        bare[2*x:2*x+2,2*x:2*x+2]+=.45*(fields@fields)*unit
    for x,hop in enumerate(bonds):
        first=slice(2*x,2*x+2)
        second=slice(2*x+2,2*x+4)
        bare[first,second]=-hop
        bare[second,first]=-hop
    masses=np.linalg.eigvalsh(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))
    delta=masses[3]-masses[2]
    staggering=np.kron(np.diag([1.,-1.,1.]),unit)
    h=np.kron(np.eye(4),bare)+np.kron(np.diag(masses),staggering)
    h0=np.kron(np.eye(4),bare)
    convert=np.zeros((4,4))
    convert[3,2]=1
    ev,vec=np.linalg.eigh(h)
    beta=1.7
    w=np.exp(-beta*(ev-ev.min()))
    w/=w.sum()
    diff=ev[None,:]-ev[:,None]
    thermal_kernel=np.broadcast_to(beta*w[:,None],diff.shape).copy()
    np.divide(w[:,None]-w[None,:],diff,out=thermal_kernel,where=abs(diff)>1e-11)
    thermal={}
    for label,mask in [("all",[1,1,1]),("left",[1,0,0]),("middle",[0,1,0])]:
        local=np.kron(np.diag(mask),unit)
        xop=np.kron(convert,local)
        sop=np.kron(convert+convert.T,local@staggering)
        gen=xop-xop.T
        j=h0@gen-gen@h0
        assert np.max(abs(h@gen-gen@h-delta*sop-j))<1e-13
        bound=np.kron(np.diag([0.,0.,-1.,1.]),staggering@local@local)
        diagonal=-2*np.dot(w,np.diag(vec.T@bound@vec))
        s=vec.T@sop@vec
        flow=vec.T@j@vec
        chi=float(np.sum(thermal_kernel*s**2))
        cross=float(np.sum(thermal_kernel*s*flow))
        assert abs(delta*chi+cross-diagonal)<2e-13
        thermal[label]={"source_susceptibility":chi,"occupation_only":float(diagonal/delta),
                        "integrated_edge_source_cross_response":cross}
    # Relative phase zero between two real flavor amplitudes. All three sites
    # retain their compatible flux states and the same support wavefunction.
    init=np.kron(np.array([0.,1.,0.]),np.linalg.eigh(support)[1][:,0])
    ea,ua=np.linalg.eigh(bare+masses[3]*staggering)
    eb,ub=np.linalg.eigh(bare+masses[2]*staggering)
    site=np.kron(np.diag([1.,0.,0.]),unit)
    ja=bare@site-site@bare
    def read(t):
        a=ua@(np.exp(-1j*ea*t)*(ua.T@init))
        b=ub@(np.exp(-1j*eb*t)*(ub.T@init))
        return np.vdot(a,site@b)/2,np.vdot(a,ja@b)/2
    def parts(v):
        return [float(v.real),float(v.imag)]
    ts=[]
    nodes,weights=np.polynomial.legendre.leggauss(40)
    for end in (.8,2.1,4.1):
        local,flow=read(end)
        hist=np.array([read(t) for t in (1+nodes)*end/2])
        from_mass,from_current=1j*end/2*(weights@hist)*np.array([delta,1.])
        assert abs(local-from_mass-from_current)<2e-13
        ts.append({"time":end,"left_coherence_re_im":parts(local),
                   "occupancy_mass_contribution_re_im":parts(from_mass),
                   "boundary_contribution_re_im":parts(from_current),
                   "instantaneous_edge_matrix_element_re_im":parts(flow)})
    return {"explicit_inputs":{"site_background_charge":[0,-1,0],"staggering":[1,-1,1],
                 "electric_coefficient":.9,"support_bias":.22,"support_tunnel":.37,
                 "hopping_means":[.8,.58],"hopping_fractional_changes":[.4,-.25],"beta":beta},
            "mass_pair":masses[2:].tolist(),"physical_states":len(ev),"electric_links_by_site":fluxes.tolist(),
            "thermal":thermal,"coherent_pulse":ts}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-12,rel_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=sample()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(path.read_text(encoding="utf8")))
        print("3412 local Ward boundary current and finite-time coherence verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
