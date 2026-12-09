"""Two physical tags: Wick noise, finite-box mode response, and a magnetic slab."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


K = .124
DAMPING = .25
TAGS = 2
SITES = [(0,0), (1,0), (1,1)]  # x,z; other coordinates zero
IJ = [(0,1),(1,2),(2,0)]


def contractions(edges, cov):
    value = 0j
    for perm in itertools.permutations(range(len(edges))):
        seen, cycles = set(), 0
        for i in range(len(edges)):
            if i not in seen:
                cycles += 1
                while i not in seen:
                    seen.add(i)
                    i = perm[i]
        term = complex(TAGS**cycles)
        for i, j in enumerate(perm):
            term *= cov[edges[i][1], edges[j][0]]
        value += term
    return value


def shifted_moment(g, damping, second):
    kernel = np.eye(3) + damping*g
    cov = np.linalg.solve(kernel, g)
    norm = np.linalg.det(kernel).real**(-TAGS)
    if not second:
        return norm * contractions(IJ,cov).imag
    a = contractions(IJ+[(j,i) for i,j in IJ],cov)
    b = contractions(IJ+IJ,cov)
    return norm * (a-b).real/2


def local_moments(g):
    mean = shifted_moment(g,DAMPING,False)
    variance = shifted_moment(g,2*DAMPING,True)-mean**2
    check = (-TAGS*(TAGS**2-1) * (g[0,1]*g[1,2]*g[2,0]).imag
             / np.linalg.det(np.eye(3)+DAMPING*g).real**(TAGS+2))
    assert abs(mean-check) < 2e-15 and variance > 0
    return mean, variance


def uniform_slab(L, radius, flux):
    # Open in x=-radius,...,radius+1 and periodic in y,z,time.
    p = 2*math.pi*np.arange(L)/L
    py, pz, pt = np.ix_(p,p,p)
    base = 1 - 2*K*(np.cos(py)+np.cos(pt))
    def diagonal(x):
        return base - 2*K*np.cos(pz+flux*(x-.5))
    left, right = diagonal(-radius), diagonal(radius+1)
    for j in range(1,radius+1):
        left = diagonal(-radius+j) - K**2/left
        right = diagonal(radius+1-j) - K**2/right
    det = left*right-K**2
    aa, bb, ab = right/det, left/det, K/det
    block = ((aa,ab),(ab,bb))
    return np.array([[np.mean(block[x][u]*np.exp(1j*(z-v)*pz))
                      for u,v in SITES] for x,z in SITES])


def periodic_tangent(L):
    # dK/dA on the actual z links for A_z(x)=amplitude*sin(k*(x-1/2)).
    # Direct inversion of the two inserted momentum lines, no field matching identity.
    k = 2*math.pi/L
    hk = 2*math.sin(k/2)
    p = k*np.arange(L)
    px, py, pz = np.ix_(p,p,p)
    g = np.zeros((3,3), complex)
    derivative = np.zeros_like(g)
    contact = bubble = 0.
    for cos_t in np.cos(p):
        yz = np.cos(py)+np.cos(pz)+cos_t
        gp = 1/(1-2*K*(yz+np.cos(px)))
        plus = 1/(1-2*K*(yz+np.cos(px+k)))
        minus = 1/(1-2*K*(yz+np.cos(px-k)))
        contact += np.mean(2*K*np.cos(pz)*gp)/L
        bubble += np.mean((2*K*np.sin(pz))**2*gp*plus)/L
        for i,(x,z) in enumerate(SITES):
            modulation = (np.exp(1j*k*(x-.5))*plus-np.exp(-1j*k*(x-.5))*minus)/(2j)
            tangent = -2*K*np.sin(pz)*gp*modulation
            for j,(u,v) in enumerate(SITES):
                phase = np.exp(1j*((x-u)*px+(z-v)*pz))
                g[i,j] += np.mean(phase*gp)/L
                derivative[i,j] += np.mean(phase*tangent)/L
    np.testing.assert_allclose(derivative, derivative.conj().T, atol=1e-15)
    g = g.real
    eps = .0001
    slope = (shifted_moment(g+eps*derivative,DAMPING,False)
             -shifted_moment(g-eps*derivative,DAMPING,False))/(2*eps*hk)
    pure = -TAGS*(TAGS**2-1)*g[0,1]*g[1,2]*g[2,0]/(
        2*np.linalg.det(np.eye(3)+DAMPING*g)**(TAGS+2))
    kernel = contact-bubble
    variance_B = hk**2/kernel
    _, variance_j = local_moments(g)
    predicted = pure*(1-kernel/contact)
    assert math.isclose(slope,predicted,rel_tol=3e-9)
    cross = slope*variance_B*math.sqrt(2/L**4)
    return {"L": L, "k": k, "constant_flux_coefficient": pure,
            "raw_chirality_variance": variance_j, "raw_chirality_sd": math.sqrt(variance_j),
            "Kzz": kernel, "N_field_variance": variance_B, "cosine_vertex": slope,
            "vertex_from_field_identity": predicted, "N_single_site_mixed": cross,
            "independent_draws_per_N_per_V_unit_relative_rms": variance_j/(2*slope**2*variance_B)}


def signed_wick_terms():
    # Real covariances: group identical products before taking Im(P) Im(Q).
    terms = defaultdict(int)
    for sign in (1,-1):
        other = [(3+j,3+i) if sign == 1 else (3+i,3+j) for i,j in IJ]
        edges = IJ+other
        for perm in itertools.permutations(range(6)):
            seen, cycles = set(), 0
            for i in range(6):
                if i not in seen:
                    cycles += 1
                    while i not in seen:
                        seen.add(i)
                        i = perm[i]
            monomial = tuple(sorted(tuple(sorted((edges[i][1],edges[j][0])))
                                    for i,j in enumerate(perm)))
            terms[monomial] += sign*TAGS**cycles
    return {m:w for m,w in terms.items() if w}


def all_site_port(row):
    L, k = row["L"], row["k"]
    momentum = np.cos(k*np.arange(L))
    spectrum = 1/(1-2*K*sum(np.ix_(momentum,momentum,momentum,momentum)))
    green = np.fft.ifftn(spectrum).real
    orbits = defaultdict(float)
    one_time = defaultdict(float)
    for x,z,y,t in itertools.product(range(L),repeat=4):
        # Overall inversion, interchange x,z plus a triangle reversal, and transverse D4.
        longitudinal = min(tuple(sorted((x,z))),tuple(sorted(((-x)%L,(-z)%L))))
        transverse = tuple(sorted((min(y,L-y),min(t,L-t))))
        orbits[longitudinal + transverse] += momentum[x]
        if t == 0:
            one_time[longitudinal + transverse] += momentum[x]
    reps = np.array(list(orbits))
    sites = np.array([(x,z,0,0) for x,z in SITES])
    points = np.concatenate((np.broadcast_to(sites,(len(reps),3,4)),sites+reps[:,None,:]),axis=1)
    indices = (points[:,:,None,:]-points[:,None,:,:])%L
    g = green[tuple(indices.transpose(3,0,1,2))]
    kernel = np.eye(6)+DAMPING*g
    cov = np.linalg.solve(kernel,g)
    total = np.zeros(len(reps))
    for monomial, weight in signed_wick_terms().items():
        value = np.full(len(reps),float(weight))
        for i,j in monomial:
            value *= cov[:,i,j]
        total += value
    corr = total/(2*np.linalg.det(kernel)**TAGS)
    assert math.isclose(corr[0],row["raw_chirality_variance"],rel_tol=1e-10)
    variance = float(np.array(list(orbits.values())) @ corr)
    time_var = float(np.array([one_time[key] for key in orbits]) @ corr)
    return {"L":L, "distinct_separations":len(reps),"flat_chirality_cosine_variance":variance,
            "single_time_slice_raw_cosine_variance":time_var,
            "independent_draws_per_N_unit_relative_rms":variance/(row["cosine_vertex"]**2*row["N_field_variance"]),
            "time_separated_read": positive_time(row,spectrum,green,time_var)}


def positive_time(row,spectrum,green,time_var):
    L, k = row["L"], row["k"]
    px,pz,_,_ = np.ix_(*[k*np.arange(L)]*4)
    hk = 2*math.sin(k/2)
    sines = np.sin(pz)
    flat = np.array([[green[(x-u)%L,(z-v)%L,0,0] for u,v in SITES] for x,z in SITES])
    norm = float(np.linalg.det(np.eye(3)+DAMPING*flat))**(-TAGS-2)
    contact = 2*K*flat[1,2]
    B, mixed = [], []
    cosines = [np.cos((SITES[i][0]-SITES[j][0])*px+(SITES[i][1]-SITES[j][1])*pz
                      +k*(SITES[i][0]-.5)) for i,j in IJ]
    for frequency in range(L):
        # Fourier transforming the perturbation of each original bond (not the matching formula).
        pair = spectrum*np.roll(spectrum,(-1,-frequency),axis=(0,3))
        cuts = [2*K*np.mean(pair*sines*c) for c in cosines]
        tangent = 0.
        for edge,cut in enumerate(cuts):
            (a,b),(c,d) = IJ[(edge+1)%3],IJ[(edge+2)%3]
            tangent += cut*flat[a,b]*flat[c,d]
        vertex = -TAGS*(TAGS**2-1)*norm*tangent/hk
        kernel = contact - (2*K)**2*np.mean(sines**2*pair)
        B.append(hk**2/kernel)
        mixed.append(vertex*B[-1])
    bt, xt = np.fft.ifft(B).real, np.fft.ifft(mixed).real
    np.testing.assert_allclose(xt[1:],row["constant_flux_coefficient"]*bt[1:],atol=8e-14)
    return [{"t":t, "N_BB":bt[t], "N_chirality_B":xt[t],
             "independent_draws_per_N_unit_relative_rms":time_var*bt[0]/xt[t]**2}
            for t in (1,4,8)]


def records():
    slabs = []
    for L, radius in ((32,16),(48,24),(64,32)):
        rows = []
        for b in (0., .001, .05, .20, -.20):
            g = uniform_slab(L,radius,b)
            mean, var = local_moments(g)
            rows.append({"b": b, "mean": mean, "variance": var,
                         "draws_unit_relative_rms_single_local_read": var/mean**2 if b else None})
        assert abs(rows[-2]["mean"] + rows[-1]["mean"]) < 1e-15
        slabs.append({"period_three_axes":L, "x_sites":2*radius+2, "rows":rows})
    periodic = [periodic_tangent(L) for L in (16,24,32)]
    return {"kappa":K,"lambda":DAMPING,"tagged_flavours":TAGS,
            "finite_periodic": periodic, "open_slabs": slabs,
            "all_site_same_two_labels": [all_site_port(periodic[0]), all_site_port(periodic[2])]}


def clean(v):
    if isinstance(v, dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, float):
        return 0. if abs(v)<1e-17 else float(f"{v:.10g}")
    return v


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-9,abs_tol=3e-16)
    return a==b


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=clean(records())
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert same(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3401 independent checks passed")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(out["finite_periodic"][-1],indent=2))
        print(json.dumps(out["open_slabs"][-1],indent=2))
