"""Directional transfer of a transverse shear and two reciprocal mechanical coordinates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rot(a):
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


def axis_cross(n):
    return np.array([[0.,-n[2],n[1]],[n[2],0.,-n[0]],[-n[1],n[0],0.]])


def shortest(first, last):
    cross=axis_cross(np.cross(first,last))
    return np.eye(3)+cross+cross@cross/(1+first@last)


def bases(n):
    first=np.array([1.,0,0]) if abs(n[0])<.9 else np.array([0.,1.,0.])
    x=first-n*(n@first)
    x/=np.linalg.norm(x)
    y=np.cross(n,x)
    return np.stack([(np.outer(x,x)-np.outer(y,y))/np.sqrt(2),
                     (np.outer(x,y)+np.outer(y,x))/np.sqrt(2)])


def connectors(path):
    result=[]
    for n,m in zip(path,path[1:]):
        trans=shortest(n,m)
        on_tensors=np.stack([trans@b@trans.T for b in bases(n)])
        result.append(np.einsum("aij,bij->ab",bases(m),on_tensors))
    return result


def chain(links,squared_frequency):
    # Four independent supports. Every joint is a positive reciprocal spring.
    n=len(links)+1
    incidence=np.zeros((2*(n-1),2*n))
    for j,link in enumerate(links):
        row=slice(2*j,2*j+2)
        incidence[row,2*j:2*j+2]=-link
        incidence[row,2*j+2:2*j+4]=np.eye(2)
    stiffness=2*np.eye(2*n)+incidence.T@incidence
    greens=np.linalg.inv(stiffness-squared_frequency*np.eye(2*n))
    return stiffness,greens[-2:,:2]


def product(links):
    answer=np.eye(2)
    for link in links:
        answer=link@answer
    return answer


def small(a):
    return np.round(np.asarray(a),9).tolist()


def audit():
    x=np.array([1.,0.,0.])
    z=np.array([0.,0.,1.])
    arc=math.pi/3
    h=np.array([np.cos(arc),np.sin(arc),0.])
    forward=connectors([z,x,h,z])
    reverse=connectors([z,h,x,z])
    f,r=product(forward),product(reverse)
    np.testing.assert_allclose(f,rot(2*arc),atol=1e-12)
    np.testing.assert_allclose(r,rot(-2*arc),atol=1e-12)
    flat=[np.eye(2)]*3
    frames=[rot(t) for t in (0,.27,-.51,0)]
    changed=[frames[j+1]@mat@frames[j].T for j,mat in enumerate(forward)]
    np.testing.assert_allclose(product(changed),f,atol=1e-12)
    scalar_gains=[]
    for energy in (.5+.07j,2.6+.13j,4+.2j):
        k0,g0=chain(flat,energy)
        k,gf=chain(forward,energy)
        _,gr=chain(reverse,energy)
        _,gg=chain(changed,energy)
        g=g0[0,0]
        assert abs(g)>1e-5
        np.testing.assert_allclose(gf,g*f,atol=1e-12)
        np.testing.assert_allclose(gr,g*r,atol=1e-12)
        np.testing.assert_allclose(gg,gf,atol=1e-12)
        np.testing.assert_allclose(np.linalg.eigvalsh(k),np.linalg.eigvalsh(k0),atol=1e-12)
        scalar_gains.append([g.real,g.imag])
    eigen,modes=np.linalg.eigh(k)
    assert eigen.min()>1.9
    multiplicity=int(sum(abs(eigen-eigen[0])<1e-10))
    proj=modes[:,:multiplicity]@modes[:,:multiplicity].T
    np.testing.assert_allclose(proj[-2:,:2],f/4,atol=1e-12)
    # A mechanical rotation of an isotropic scalar coupling vanishes on both shears.
    for t in bases(z):
        turns=shortest(z,z)
        turns[:2,:2]=rot(np.pi/2)
        np.testing.assert_allclose(turns@t@turns.T,-t,atol=1e-12)
    half=(f[1,0]-r[1,0])/2
    return {"round":2328,"directions_forward_z_x_h_z":small([z,x,h,z]),
            "oriented_solid_angle_sr":small(arc),"ideal_normalized_transfer_forward":small(f),
            "ideal_normalized_transfer_reverse":small(r),
            "half_difference_cross_reading":small(half),"flat_scalar_half_difference":0.,
            "assumed_each_normalized_reading_error":.05,
            "tensor_lower_at_assumed_error":small(half-.05),
            "flat_upper_at_assumed_error":.05,
            "four_site_passive_squared_frequencies":small(eigen),
            "lowest_eigenvalue_multiplicity":multiplicity,
            "positive_full_port_weight_cross_block_singular_values":small(np.linalg.svd(proj[-2:,:2],compute_uv=False)),
            "three_scalar_frequency_gains_real_imag":small(scalar_gains),
            "mechanical_links_reproduce_tensor_on_each_registered_bend":True,"experimental":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(audit(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        if out.read_bytes()!=data:
            raise SystemExit("2328 independent result mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(data)
    print("2328 independent",hashlib.sha256(data).hexdigest()[:12])
