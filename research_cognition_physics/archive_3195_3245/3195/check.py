"""Four-atom ring spectroscopy with separately declared local inputs."""
import argparse
from itertools import combinations_with_replacement, permutations, product
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def orbitals():
    pairs = list(combinations_with_replacement(range(4), 2))
    for up, down in product(pairs, repeat=2):
        yield tuple(up.count(j) for j in range(4)) + tuple(down.count(j) for j in range(4))


BASIS = list(orbitals())
INDEX = {v: i for i, v in enumerate(BASIS)}
IA = INDEX[(1, 0, 1, 0, 0, 1, 0, 1)]
IB = INDEX[(0, 1, 0, 1, 1, 0, 1, 0)]
BONDS = [(0,1), (1,2), (2,3), (3,0)]


def bands(depth, long_depth, recoil, modes=16):
    n = np.arange(-modes, modes+1)
    offdiag = np.diag(np.full(len(n)-1,-long_depth/4),1) + np.diag(np.full(len(n)-2,depth/4),2)
    half_splits = []
    for k in (0, 0.5):
        eig = np.linalg.eigvalsh(offdiag + offdiag.T + np.diag((n+k)**2))
        half_splits.append(float((eig[1]-eig[0])*recoil/2))
    return float(np.mean(half_splits)), half_splits


def local_operators():
    n = np.array(BASIS)
    total = n[:,:4] + n[:,4:]
    repulsion = np.sum(total*(total-1), axis=1)/2
    spin = (n[:,:4]-n[:,4:])/2
    forward = np.zeros((4,len(n),len(n)))
    for j, ket in enumerate(BASIS):
        for bond,(u,v) in enumerate(BONDS):
            for off in (0, 4):
                src, dst = u+off, v+off
                if ket[src]:
                    bra = list(ket)
                    bra[src] -= 1
                    bra[dst] += 1
                    forward[bond,INDEX[tuple(bra)],j] = sqrt(ket[src]*(ket[dst]+1))
    return repulsion, spin, forward


DOUBLES, SPIN, FORWARD = local_operators()


def local_integrals(depth, long_depth, edge):
    """Integrals of left and right orbitals for an isolated balanced well pair."""
    n = np.arange(-17,18)
    short = np.diag(np.full(len(n)-2,depth/4),2)
    long = np.diag(np.full(len(n)-1,-long_depth/4),1)
    hop = short + long
    u = -pi + (np.arange(512)+0.5) * (2*pi/512)
    states = []
    # For common Dirichlet walls the even orbital is antiperiodic, the odd periodic.
    for i,k in enumerate((0.5,0) if edge == "Dirichlet" else (0,0.5)):
        _,vectors = np.linalg.eigh(hop + hop.T + np.diag((n+k)**2))
        phi = np.exp(1j*np.outer(u,n+k)) @ vectors[:,i] / sqrt(2*pi)
        real = phi.real if np.linalg.norm(phi.real)>np.linalg.norm(phi.imag) else phi.imag
        if real[5*len(u)//8] < 0:
            real = -real
        states.append(real)
    w = np.array([states[0]+states[1],states[0]-states[1]])/sqrt(2)
    assert np.max(abs(w @ w.T * (2*pi/len(u))-np.eye(2))) < 1e-11
    return np.einsum("ai,bi,ci,di->abcd",w,w,w,w)*(2*pi/len(u))


def pair_annihilators(up, down):
    """All ordered a_(l,t) a_(k,s), with the post-annihilation state retained."""
    keys = {}
    entries = []
    for i,ket in enumerate(BASIS):
        for k,l in product(range(4),repeat=2):
            m = list(ket)
            if m[k+up] == 0:
                continue
            amp = sqrt(m[k+up])
            m[k+up] -= 1
            if m[l+down] == 0:
                continue
            amp *= sqrt(m[l+down])
            m[l+down] -= 1
            j = keys.setdefault(tuple(m),len(keys))
            entries.append((4*k+l,j,i,amp))
    ops = np.zeros((16,len(keys),len(BASIS)))
    for channel,j,i,amp in entries:
        ops[channel,j,i] = amp
    return ops


PAIR_CHANNELS = [pair_annihilators(a,b) for a,b in product((0,4),repeat=2)]


def continuum_contact(depths,p,edge):
    x,y = [local_integrals(d,p["scalar_long_depth_Er"],edge) for d in depths]
    xs,ys = [0,1,1,0],[0,0,1,1]
    tensor = x[np.ix_(xs,xs,xs,xs)]*y[np.ix_(ys,ys,ys,ys)]
    h,m = p["planck_J_s"],p["rb87_mass_kg"]
    a_s = p["spin_independent_scattering_length_in_bohr"]*p["bohr_radius_m"]
    az = sqrt(h/(4*pi**2*m*p["z_trap_Hz"]))
    contact = h*a_s/(pi*m) * (2*pi/p["lambda_m"])**2 / (sqrt(2*pi)*az)
    tensor *= contact
    potential = np.zeros((100,100))
    for channel in PAIR_CHANNELS:
        potential += np.einsum("pq,pri,qrj->ij",tensor.reshape(16,16),channel,channel,optimize=True)/2
    return potential, tensor


def spectrum(jx, jy, U, gradients, flux, contact=None):
    dx, dy = gradients
    diag = SPIN @ np.array([0,dx,dx+dy,dy])
    if contact is None:
        diag = diag + DOUBLES*U
    # All Peierls phase lives on bond 3->0; no change to local |J|.
    amps = -np.array([jx,jy,jx,jy*np.exp(1j*flux)])
    hop = np.einsum("i,ijk->jk",amps,FORWARD)
    h = hop + hop.conj().T + np.diag(diag)
    if contact is not None:
        h += contact
    energies, vec = np.linalg.eigh(h)
    weights = abs(vec[IA])**2 + abs(vec[IB])**2
    ids = np.sort(np.argsort(weights)[-2:])
    return energies[ids], weights[ids], ids


def action_order_count():
    # Exactly one atom moves along each oriented edge; 4! time orderings.
    weights = []
    for order in permutations(range(4)):
        occupation = np.ones(4, dtype=int)
        denominators = []
        for i, edge in enumerate(order):
            occupation[edge] -= 1
            occupation[(edge+1)%4] += 1
            if i < 3:
                denominators.append(int(np.sum(occupation*(occupation-1))//2))
        weights.append(1/np.prod(denominators))
    return {str(w): weights.count(w) for w in sorted(set(weights))}, sum(weights)


def setting_detail(s, p, recoil, factor=1.0, depth_shift=0):
    depths = np.array(s["short_depths_Er"]) + depth_shift
    bare = [bands(d,p["scalar_long_depth_Er"],recoil)[0] for d in depths]
    local_U = np.array(bare)/np.array(s["tunneling_over_U"])
    U = float(np.mean(local_U))
    jx, jy = np.array(bare)*factor
    grad = p["gradient_xy_Hz"]
    spectral = []
    for flux in p["fluxes_in_units_pi"]:
        e, w, ids = spectrum(jx,jy,U,grad,flux*pi)
        spectral.append(dict(flux_pi=flux, gap_Hz=float(np.diff(e)[0]),
                             energies_Hz=list(e), neel_weights=list(w), indices=ids.tolist()))
    eps = p["phase_step_rad"]
    def curvature(step):
        zero = np.array(spectral[0]["energies_Hz"])
        plus = spectrum(jx,jy,U,grad,step)[0]
        minus = spectrum(jx,jy,U,grad,-step)[0]
        return (minus+plus-2*zero)/step**2
    curv = curvature(eps)
    assert max(abs(curv-curvature(eps*2))) < 2e-4
    leading = 80*(jx*jy)**2/U**3
    return dict(Jxy_base_Hz=bare, Uxy_from_reported_local_ratios_Hz=list(local_U),
                mean_U_Hz=U, effective_J_multiplier=factor, fourth_order_gap_Hz=leading,
                spectrum=spectral, band_curvatures_Hz_per_rad_squared=list(curv),
                doublet_gap_curvature_Hz_per_rad_squared=curv[1]-curv[0])


def calculate():
    p = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    recoil = p["planck_J_s"]/(2*p["rb87_mass_kg"]*p["lambda_m"]**2)
    counts, per = action_order_count()
    assert per == 20 and len(BASIS) == 100
    for s in p["settings"]:
        for depth in s["short_depths_Er"]:
            delta = bands(depth,p["scalar_long_depth_Er"],recoil,16)[0]-bands(depth,p["scalar_long_depth_Er"],recoil,20)[0]
            assert abs(delta) < 1e-8
    result = {}
    for factor in p["fixed_uniform_hopping_enhancements"]:
        rows = [setting_detail(s,p,recoil,factor) for s in p["settings"]]
        freq = [s["frequency_Hz"] for s in p["settings"]]
        pred = freq[0]*rows[1]["spectrum"][0]["gap_Hz"]/rows[0]["spectrum"][0]["gap_Hz"]
        lead = freq[0]*rows[1]["fourth_order_gap_Hz"]/rows[0]["fourth_order_gap_Hz"]
        result[str(factor)] = dict(settings=rows, slow_Hz_transfer_exact=pred,
                                   slow_Hz_transfer_fourth=lead, slow_Hz_measured=freq[1])
    material = {}
    for edge in ("Dirichlet","Neumann"):
        detail = []
        for s in p["settings"]:
            depths = s["short_depths_Er"]
            bare = [bands(d,p["scalar_long_depth_Er"],recoil)[0] for d in depths]
            mat, tensor = continuum_contact(depths,p,edge)
            eig,weight,_ = spectrum(*bare,0,p["gradient_xy_Hz"],0,contact=mat)
            onsite = tensor[0,0,0,0]
            local,_,_ = spectrum(*bare,onsite,p["gradient_xy_Hz"],0)
            detail.append(dict(U_Hz=onsite, J_over_U=list(np.array(bare)/onsite),
                               assisted_hopping_Hz_xy=[-tensor[0,0,0,i] for i in (1,3)],
                               absolute_gap_Hz=float(np.diff(eig)[0]),
                               onsite_only_gap_Hz=float(np.diff(local)[0]), neel_weights=list(weight)))
        transfer = p["settings"][0]["frequency_Hz"]*detail[1]["absolute_gap_Hz"]/detail[0]["absolute_gap_Hz"]
        material[edge]=dict(settings=detail,slow_Hz_using_fast=transfer)
    sensitivities = []
    for s in p["settings"]:
        freq = []
        for offsets in product((-1,1),repeat=2):
            depths = np.array(s["short_depths_Er"]) + np.array(offsets)*p["short_depth_reported_width_Er"]
            bare = [bands(d,p["scalar_long_depth_Er"],recoil)[0] for d in depths]
            mat,_ = continuum_contact(depths,p,"Dirichlet")
            ev,_,_ = spectrum(*bare,0,p["gradient_xy_Hz"],0,contact=mat)
            freq.append(float(np.diff(ev)[0]))
        sensitivities.append([min(freq),max(freq)])
    transfer_corners = [p["settings"][0]["frequency_Hz"]*b/a for a,b in product(*sensitivities)]
    return dict(round=3195, recoil_Hz=recoil, continuum_contact=material, denominators_per_oriented_cycle=counts,
                absolute_frequencies_short_depth_corner_ranges_Hz=sensitivities,
                fast_normalized_slow_short_depth_corner_range_Hz=[min(transfer_corners),max(transfer_corners)],
                ring_exchange_coefficient_per_orientation=per, models=result)


def normalized(data):
    if isinstance(data, dict):
        return {k: normalized(v) for k,v in data.items()}
    if isinstance(data, list):
        return [normalized(v) for v in data]
    return float(f"{data:.7g}") if isinstance(data,(float,np.floating)) else data


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=normalized(calculate())
    path=ROOT/"results.json"
    if args.check:
        assert answer == json.loads(path.read_text(encoding="utf-8"))
        print("3195 continuum bands, fourth-order paths and 100-state holdout verified")
    else:
        path.write_text(json.dumps(answer,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
