"""Independent floating-Gaussian Coulomb surface and HD+ isotope/transition tests."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

OUT = Path(__file__).with_name("independent_results.json")
PROTON = 1836.152673426
DEUTERON = 3670.482967655
HARTREE_THZ = 6579.6839204999
ALPHA = 1/137.035999177
ATOMIC_TIME = 2.4188843265864e-17
OBS = [1.314925752910,58.60505216424]
EXACT_NONRELATIVISTIC_A = [0.00669753,5.81113]


def boys0(x):
    root = np.sqrt(x)
    safe = np.maximum(root, 1e-100)
    erf = np.fromiter((math.erf(xi) for xi in root.ravel()),float,count=root.size).reshape(root.shape)
    return np.where(x < 1e-13, 1-x/3, 0.5*math.sqrt(math.pi)*erf/safe)


def surface(radii, n_alpha, n_centers):
    alphas = np.geomspace(.045, 1000, n_alpha)
    center = np.repeat(.5*np.linspace(0,1,n_centers),n_alpha)
    a = np.tile(alphas,n_centers)
    p = a[:,None]+a
    ab = a[:,None]*a/p
    norm = (2*np.sqrt(a[:,None]*a)/p)**1.5

    def terms(r, image):
        left, right = center[:,None], image*center
        dz2 = (r*(left-right))**2
        s = norm*np.exp(-ab*dz2)
        centroid = r*(a[:,None]*left+a*right)/p
        attraction = (-2*np.sqrt(p/math.pi)
                      *(boys0(p*(centroid-r/2)**2)+boys0(p*(centroid+r/2)**2)))
        return s, s*(ab*(3-2*ab*dz2)+attraction)
    energies = []
    for r in radii:
        s, h = terms(r,1)
        si, hi = terms(r,-1)
        vals, vecs = np.linalg.eigh(s+si)
        keep = vals>1e-10*vals[-1]
        v = vecs[:,keep]/np.sqrt(vals[keep])
        energies.append(np.linalg.eigvalsh(v.T@(h+hi)@v)[0]+1/r)
    return np.array(energies)


def interpolate(x, table_x, table_y):
    step = table_x[1]-table_x[0]
    rows = np.clip(np.floor((x-table_x[0])/step).astype(int)-1,0,len(table_x)-4)
    z = (x-table_x[rows])/step
    result = np.zeros_like(x)
    for j in range(4):
        basis = np.ones_like(x)
        for k in range(4):
            if k != j:
                basis *= (z-k)/(j-k)
        result += basis*table_y[rows+j]
    return result


def readouts(x,v,n,mp,md):
    # Dirichlet radial equation with a fourth-order finite-difference kinetic term.
    mu = mp*md/(mp+md)
    r = np.linspace(x[0],x[-1],n+2)[1:-1]
    step = r[1]-r[0]
    potential = interpolate(r,x,v)
    pref = 1/(24*mu*step**2)
    d2 = np.diag(np.full(n,30.))
    for offset, value in [(1,-16.),(2,1.)]:
        d2 += np.diag(np.full(n-offset,value),offset)+np.diag(np.full(n-offset,value),-offset)
    d2[0,0] -= 1
    d2[-1,-1] -= 1
    energies, vectors = [], []
    for ell in [0,1]:
        h = pref*d2 + np.diag(potential + ell*(ell+1)/(2*mu*r**2))
        e,w = np.linalg.eigh(h)
        energies.append(e[:2])
        vectors.append(w[:,:2])
    gaps = energies[1]-energies[0][0]
    dcoeff = (md-mp)/(2*(md+mp+1))
    dip = np.abs((vectors[0][:,0]*r) @ vectors[1])*abs(dcoeff)
    rates = (4/9)*ALPHA**3*gaps**3*dip**2/ATOMIC_TIME
    return {"frequency_THz":np.round(HARTREE_THZ*gaps,7).tolist(),
            "body_dipole_matrix_ea0":np.round(dip,7).tolist(),
            "partial_E1_decay_per_s":np.round(rates,7).tolist()}


def run():
    rows=[]
    for count, nb, nc, radial in [[81,9,4,240],[101,14,5,340],[121,19,6,440]]:
        x = np.linspace(.6,5.1,count)
        v = surface(x,nb,nc)
        r2 = surface([2.],nb,nc)[0]
        hd = readouts(x,v,radial,PROTON,DEUTERON)
        rows.append({"radial_n":radial,"electronic_exponents":nb,"centers_nonnegative":nc,
                     "clamped_2a0_Eh":round(float(r2),8),"HDplus":hd})
    h2 = readouts(x,v,radial,PROTON,PROTON)
    hd = rows[-1]["HDplus"]
    delta = np.array(hd["frequency_THz"])-OBS
    assert max(abs(delta/OBS))<.003
    assert abs(rows[-1]["clamped_2a0_Eh"]+.6026342145)<5e-5
    assert max(abs(np.array(hd["partial_E1_decay_per_s"])/EXACT_NONRELATIVISTIC_A-1))<.03
    assert all(rate==0 for rate in h2["partial_E1_decay_per_s"])
    return {"calculation":rows,"H2plus_same_electronic_surface":h2,
            "HDplus_measured_spin_averaged_frequencies_THz":OBS,
            "residual_GHz":np.round(delta*1000,5).tolist(),
            "held_separate_three_body_theory_partial_rates_per_s":EXACT_NONRELATIVISTIC_A,
            "rate_fractional_residual":np.round(np.array(hd["partial_E1_decay_per_s"])/EXACT_NONRELATIVISTIC_A-1,6).tolist()}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    settings=p.parse_args()
    result=run()
    if settings.check:
        assert json.loads(OUT.read_text(encoding="utf-8"))==result
        print("3176 independent OK: two HD+ lines, isotope parity, and two partial rates")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

