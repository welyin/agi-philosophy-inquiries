"""Tree cross section for inclusive neutrino conversion on the original orbitals."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def generators():
    paulis = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]))
    z = np.diag([1, -1])
    def product(ops):
        result = np.eye(1)
        for op in ops:
            result = np.kron(result, op)
        return result
    return np.asarray([product([z]*j+[a]+[np.eye(2)]*(2-j))
                       for a in paulis for j in range(3)]+[product([z]*3)])


G = generators()
I = np.eye(8)
P = (I+1j*G[3]@G[4])/2
G5 = -1j*G[0]@G[1]@G[2]
TRANSVERSE = G[0]-1j*G[1]


def shell(m, e, b, n):
    r0 = math.sqrt((e-m)*(e+m))
    r = np.full(len(n),r0)
    for _ in range(5):
        r = r0/np.linalg.norm(n*np.sinc(r[:,None]*n/(2*np.pi*b)),axis=1)
    p = r[:,None]*n
    linear = p*np.sinc(p/(np.pi*b))
    curvature = p*np.sin(p/(2*b))*np.sinc(p/(2*np.pi*b))
    coeff = np.column_stack((linear,curvature,np.full(len(n),m)))
    assert np.max(abs(np.linalg.norm(coeff,axis=1)-e))<4e-15
    h = np.einsum("ij,jmn->imn",coeff,G)
    jac = (r/r0)/np.sum(n*n*np.sinc(p/(np.pi*b)),axis=1)
    return (I+h/e)/2, (I-h/e)/2, jac


def operators(w,v,a):
    return [TRANSVERSE@(P@(v*I-a*G5)+math.sqrt(w[0])*(I-P)),
            TRANSVERSE*math.sqrt(w[1]/2), TRANSVERSE*math.sqrt(w[2]/2)]


def angular_grid(order=20):
    z,weights = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(12)+.2)*2*np.pi/12
    x,y,zz = np.broadcast_arrays(np.sqrt(1-z[:,None]**2)*np.cos(phi),
                                 np.sqrt(1-z[:,None]**2)*np.sin(phi),z[:,None])
    return np.stack((x,y,zz),axis=-1).reshape(-1,3), np.repeat(weights/24,12)


def cross(u, masses,b,matrices,w,v,a):
    n,weights = angular_grid()
    effective, lattice, sector = 0.,0.,[]
    for i,(m,op) in enumerate(zip(masses,matrices)):
        if u <= 2*m:
            sector.append(0.)
            continue
        speed = math.sqrt(1-(2*m/u)**2)
        L = speed*(1+2*m*m/(u*u))
        effective += w[i]*L
        if i==0:
            effective += v*v*L + a*a*speed**3
        plus,minus,jac = shell(m,u/2,b,n)
        amp = plus@op@minus
        strength = np.sum(abs(amp)**2,axis=(1,2))
        partial = (3/8)*speed*(weights@(strength*jac))
        sector.append(partial)
        lattice += partial
    return dict(continuum_total=effective, lattice_total=lattice, mass_block_counts=sector)


def run():
    cfg = read(HERE/"inputs.json")
    spectrum = read(HERE/cfg["spectrum"])
    previous = read(HERE/cfg["construction"])
    weak = read(HERE/cfg["weak_protocol"])
    masses = np.array(spectrum["relative_masses"])*spectrum["reference_electron_mass_MeV"]
    original = HERE/spectrum["matter"]
    rung = read(original.parent/read(original)["masses_from"])["internal_rung"]
    M = np.full((3,3),math.sqrt(rung["links_13_23_squared"]))
    np.fill_diagonal(M,rung["diagonal"])
    M[0,1] = M[1,0] = rung["link_12"]
    eig = np.linalg.eigvalsh(M)
    np.testing.assert_allclose(eig/eig[0],masses/masses[0])
    projectors = []
    for j,mu in enumerate(eig):
        F = np.eye(3)
        for k,val in enumerate(eig):
            if k!=j:
                F = F@(M-val*np.eye(3))/(mu-val)
        projectors.append(F)
        np.testing.assert_allclose(F@M,mu*F,atol=1.e-14)
    np.testing.assert_allclose(sum(projectors),np.eye(3),atol=1.e-14)
    b = spectrum["minimum_hopping_MeV"]
    v = math.sqrt(2)*cfg["ordinary_mu_vector_per_sqrt2"]
    a = math.sqrt(2)*cfg["ordinary_mu_axial_per_sqrt2"]
    wA,wB = np.asarray(previous["weight_endpoints"])
    assert np.linalg.matrix_rank(P)==4 and np.allclose(P@P,P)
    assert all(np.allclose(P@g,g@P) for g in [*G[:3],G[6]])
    result = {}
    for u in [cfg["calibration_cm_MeV"],*cfg["low_window_MeV"],cfg["holdout_cm_MeV"]]:
        rows = [cross(u,masses,b,operators(w,v,a),w,v,a) for w in (wA,wB)]
        C = weak["contact_G_MeV_inverse_squared"]**2/(6*np.pi)
        result[str(u)] = {"A":rows[0], "B":rows[1],
                          "absolute_cross_sections_MeV_inverse2":[q["lattice_total"]*C*u*u for q in rows]}
        assert all(abs(q["lattice_total"]-q["continuum_total"])<.00035 for q in rows)
    high=result[str(cfg["calibration_cm_MeV"])]
    low=result[str(cfg["holdout_cm_MeV"])]
    assert abs(high["A"]["lattice_total"]-high["B"]["lattice_total"])<.01*high["A"]["lattice_total"]
    assert low["A"]["lattice_total"]-low["B"]["lattice_total"]>.02*low["A"]["lattice_total"]
    return {"round":3683,"normalized_total_rate_by_CM_MeV":result,
            "analytic_absolute_error_per_total_rate":.00035,
            "normalization":"one incident mu flavour; inclusive cross section in units C*s"}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=3e-12,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    values=run()
    output=json.dumps(values,indent=2,ensure_ascii=False,allow_nan=False)
    if args.write:
        (HERE/"results.json").write_text(output+"\n",encoding="utf8")
    if args.check:
        verify(values,read(HERE/"results.json"))
        print("3683 finite band inclusive weak-port test passed")
    else:
        print(output)
