"""Joint stable energy pages and the physical two-point scattering test."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OCC = np.array([0,1,1,2])


def pages(gaps, width):
    """Finest energy-only invariant labels for some positive-width common read band."""
    ordered = sorted((sum(d*x for d,x in zip(gaps,bits)), "".join(map(str,bits)))
                     for bits in itertools.product([0,1], repeat=len(gaps)))
    groups = []
    last = -math.inf
    for energy, label in ordered:
        if energy-last > width/2:
            groups.append([])
        groups[-1].append(label)
        last = energy
    assert len(groups) <= len(gaps)+1
    return groups


def green(kinetic, distance):
    if 0 < kinetic < 4:
        k = math.acos(1-kinetic/2)
        return -1j*np.exp(1j*k*distance)/math.sqrt(kinetic*(4-kinetic))
    gap = math.sqrt(kinetic*(kinetic-4))
    rho = math.copysign(2, 2-kinetic)/(abs(2-kinetic)+gap)
    return math.copysign(1, kinetic-2)*rho**distance/gap


def scatter(kinetic, n, cfg, *, detuned_label=None):
    """Unit-flux reflection and transmission, including every repeated encounter."""
    spectrum = OCC*cfg["stop_gap_J"]
    src = np.flatnonzero(OCC==n)
    if detuned_label is not None:
        a,b = cfg["unequal_gap_pair_J"]
        spectrum = np.array([0,b,a,a+b])
        src = np.array([detuned_label])
    free_energy = kinetic+spectrum[src[0]]-spectrum
    opened = np.flatnonzero((0<free_energy) & (free_energy<4))
    loc = [0,cfg["site_separation"]]
    wi = cfg["contact_ground_weight"]
    u = np.sqrt([wi,1-wi])
    q = np.outer(u,u)
    potential = np.zeros((8,8))
    potential[:4,:4] = -cfg["attraction_J"]*np.kron(q,np.eye(2))
    potential[4:,4:] = -cfg["attraction_J"]*np.kron(np.eye(2),q)
    G = np.block([[np.diag([green(x,abs(a-b)) for x in free_energy])
                   for b in loc] for a in loc])
    A = np.eye(8)-G@potential
    # Numerical certificate with surplus, via 1/inf matrix norms of the inverse.
    C = np.linalg.solve(A,np.eye(8))
    residual = np.linalg.norm(np.eye(8)-A@C,np.inf)
    assert residual < 1e-12
    upper_inv = math.sqrt(np.linalg.norm(C,1)*np.linalg.norm(C,np.inf))
    k = math.acos(1-kinetic/2)
    v = math.sqrt(kinetic*(4-kinetic))
    inc = np.vstack([np.exp(1j*k*a)*np.eye(4)[:,src]/math.sqrt(v) for a in loc])
    source = potential @ (C@inc)
    ko = np.arccos(1-free_energy[opened]/2)
    vo = np.sqrt(free_energy[opened]*(4-free_energy[opened]))
    t = (opened[:,None]==src[None,:]).astype(complex)
    r = np.zeros_like(t)
    for a,x in enumerate(loc):
        z = -1j*source[4*a+opened]/np.sqrt(vo)[:,None]
        r += np.exp(1j*ko*x)[:,None]*z
        t += np.exp(-1j*ko*x)[:,None]*z
    assert np.linalg.norm(r.conj().T@r+t.conj().T@t-np.eye(len(src))) < 2e-12
    return opened,r,t,upper_inv


def joint_test(cfg):
    read = cfg["read_center_J"]
    write = cfg["write_center_J"]
    erange, reflect = [],[]
    bounds = []
    for n in range(3):
        ids,r,t,b = scatter(read,n,cfg)
        assert np.array_equal(ids,np.flatnonzero(OCC==n))
        B = r.conj().T@r
        vals = np.linalg.eigvalsh(B)
        erange.append([float(vals[0]),float(vals[-1])])
        reflect.append(B)
        bounds.append(b)
        if n==1:
            swap_rate = abs(r[1,0])**2+abs(t[1,0])**2
    ids,r,t,b = scatter(write,0,cfg)
    bounds.append(b)
    assert max(bounds)<2.82
    by = abs(r[:,0])**2+abs(t[:,0])**2
    rho = r@r.conj().T+t@t.conj().T
    # Trace out energy and direction: retain coherence only within the same energy.
    p = marked = 0.
    for n in [0,1]:
        subset = np.flatnonzero(OCC[ids]==n)
        block = rho[np.ix_(subset,subset)]
        p += np.trace(reflect[n]@block).real
        marked += np.trace(reflect[n]@np.diag(np.diag(block))).real
    h = cfg["read_halfwidth_J"]
    # Bounds used in proof: ||A^-1||<3 and ||G'||<=4 over all four bands.
    fine_h = cfg["coherence_test_halfwidth_J"]
    assert max(bounds)/(1-4*fine_h*max(bounds)) < 3
    single_bound = 2*math.sqrt(2)*(4*3*2+2*3*4*3*2+2*3*4)
    assert single_bound < 600
    radii = cfg["class_rate_outer"]
    cells = cfg["read_cells"]
    cell_half = h/cells
    reflection_derivative = 2*(4*3.2*2+2*3.2*4*3.2*2+2*3.2*4)
    assert reflection_derivative < 450
    for n,(low,hi) in enumerate(radii):
        for j in range(cells):
            x = read-h+(2*j+1)*cell_half
            _,ar,_,inv = scatter(x,n,cfg)
            assert inv/(1-4*cell_half*inv)<3.2
            ev = np.linalg.eigvalsh(ar.conj().T@ar)
            assert low+1e-8 < ev[0]-450*cell_half
            assert ev[-1]+450*cell_half < hi-1e-8
    low_cut,hi_cut = cfg["thresholds"]
    margin = min(low_cut-radii[2][1],radii[1][0]-low_cut,
                 hi_cut-radii[1][1],radii[0][0]-hi_cut)
    joint_error = cfg["readers"]*2*math.exp(-2*cfg["shots_per_reader"]*margin**2)
    assert joint_error<.01
    per = 1200*cfg["coherence_test_halfwidth_J"]
    assert p-marked>2*per
    detuned = []
    for start,end in [(1,2),(2,1)]:
        ix,ar,at,_ = scatter(read,1,cfg,detuned_label=start)
        slot = ix.tolist().index(end)
        swap = abs(ar[slot,0])**2+abs(at[slot,0])**2
        assert swap > 0.0001
        detuned.append(dict(before=format(start,"02b"),after=format(end,"02b"),
                            change_probability=swap))
    return dict(read_R_ranges_at_center=erange, unequal_gap_address_changes=detuned,
                read_rate_outer_boxes_at_finite_width=radii,
                same_number_wrong_address_probability=swap_rate,
                probabilities_after_cold_write=dict(zip(["00","01","10"],by.tolist())),
                write_address_coherence=[rho[1,2].real,rho[1,2].imag],
                next_R_without_address_page=p,next_R_with_address_page=marked,
                next_R_separation=p-marked,
                finite_band_error_per_two_packet_prediction=per,
                extra_per_setup_error_strictly_below_for_disjoint_predictions=(p-marked)/2-per,
                number_read_per_reader=cfg["shots_per_reader"],two_reader_error_upper=joint_error,
                inverse_norm_limits_at_centers=bounds,
                max_single_effect_derivative_used=600, analytic_calculated_bound=single_bound)


def rounded(a):
    if isinstance(a,dict):
        return {k:rounded(v) for k,v in a.items()}
    if isinstance(a,list):
        return [rounded(v) for v in a]
    if isinstance(a,(float,np.floating)):
        return float(format(a,".10g"))
    return a


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    out=rounded(dict(two_stops=joint_test(cfg),protected_partitions=[
        dict(gaps_J=g,groups=pages(g,cfg["band_width_J"])) for g in cfg["examples_W4"]]))
    raw=(json.dumps(out,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_bytes())==out,"Stored results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
