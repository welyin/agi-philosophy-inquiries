"""Real-space propagation of two individually tagged packets on a finite open lattice."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
V, U, W, SIGMA, FORCE = .5, 9.9, 4., .09, .005


def matter_energy(r):
    return np.where(r == 0, U, np.where(abs(r)==1, 0., W))


def prepare(half, relative_cutoff=15):
    n = np.arange(-half,half+1)
    coord_sum = n[:,None] + n[None,:]
    relative = n[:,None] - n[None,:]
    r = np.arange(-relative_cutoff,relative_cutoff+1)
    x = .5 * np.arange(-2*half,2*half+1)
    profiles = np.zeros((2,r.size,x.size))
    # Positive Fourier half only; the symmetric packet is real in position.
    momenta = np.linspace(0.,1.2,241)
    for ki,k in enumerate(momenta):
        j = 2*V*np.cos(k/2)
        hr = np.diag(matter_energy(r)) - j*(np.eye(len(r),k=1)+np.eye(len(r),k=-1))
        _, vectors = np.linalg.eigh(hr)
        vec = vectors[:,:2].copy()
        vec *= np.sign(vec[relative_cutoff+1,:])
        assert np.max(abs(vec[::-1,0]-vec[:,0])) < 1e-12
        assert np.max(abs(vec[::-1,1]+vec[:,1])) < 1e-12
        gaussian = np.exp(-k*k/(4*SIGMA**2))
        weight = .5 if ki in (0,len(momenta)-1) else 1.
        profiles += (weight*gaussian) * vec.T[:,:,None] * np.cos(k*x)[None,None,:]
    state = np.zeros((2,n.size,n.size),dtype=complex)
    inside = abs(relative)<=relative_cutoff
    state[:,inside] = profiles[:,relative[inside]+relative_cutoff,coord_sum[inside]+2*half]
    state /= np.sqrt((abs(state)**2).sum(axis=(1,2)))[:,None,None]
    return .5*coord_sum, relative, state


def apply(psi, diagonal, hop):
    """Open at all four edges, each term moves exactly one packet."""
    z = diagonal*psi
    z[:,1:,:] += hop*psi[:,:-1,:]
    z[:,:-1,:] += hop*psi[:,1:,:]
    z[:,:,1:] += hop*psi[:,:,:-1]
    z[:,:,:-1] += hop*psi[:,:,1:]
    return z


def evolve(psi, potential, t):
    # Gershgorin bounds cover the full two-coordinate Hamiltonian.
    lo, hi = potential.min()-4*V, potential.max()+4*V
    center, radius = (lo+hi)/2, (hi-lo)/2
    diagonal = (potential-center)/radius
    z = t*radius
    degree = math.ceil(z + 12*(1+z)**(1/3) + 25)
    grid = 1 << (4*degree).bit_length()
    phase = np.exp(-1j*z*np.cos(2*np.pi*np.arange(grid)/grid))
    coeff = np.fft.fft(phase)[:degree+1]/grid
    assert max(abs(coeff[-8:])) < 1e-12
    prev, current = psi, apply(psi,diagonal,-V/radius)
    result = coeff[0]*prev + 2*coeff[1]*current
    for c in coeff[2:]:
        nxt = 2*apply(current,diagonal,-V/radius) - prev
        result += 2*c*nxt
        prev, current = current, nxt
    return result*np.exp(-1j*center*t)


def summarize(state,x,r,half):
    weights = abs(state)**2
    norm = weights.sum(axis=(1,2))
    assert np.max(abs(norm-1)) < 1e-10
    com = (weights*x).sum(axis=(1,2))
    current = V*(np.sum(state[:,:-1,:].conj()*state[:,1:,:],axis=(1,2))+
                 np.sum(state[:,:,:-1].conj()*state[:,:,1:],axis=(1,2))).imag
    order = np.vdot(state[1], np.sign(r)*state[0])
    edge = np.maximum(abs(x+r/2),abs(x-r/2)) >= half-2
    energy = (state.conj()*apply(state,matter_energy(r),-V)).sum(axis=(1,2)).real
    return dict(com=com.tolist(), velocity=current.tolist(), internal_plus_hopping=energy.tolist(),
                com_width=np.sqrt(((x-com[:,None,None])**2*weights).sum(axis=(1,2))).tolist(),
                at_last_three_sites=weights[:,edge].sum(axis=1).tolist(),
                order_in_phase=float(order.real),order_in_quadrature=float(order.imag),
                order_visibility=float(abs(order)),order_phase=float(np.angle(order)))


def protocol(half):
    x,r,initial = prepare(half)
    diag = matter_energy(r)
    state = initial
    report = {"start":summarize(state,x,r,half)}
    old = report["start"]
    work = np.zeros(2)
    for name,t,f in [("out",80,FORCE),("cross",160,-FORCE),("end",80,FORCE)]:
        state = evolve(state,diag-f*x,t)
        new = summarize(state,x,r,half)
        d_work = f*(np.array(new["com"])-old["com"])
        residual = np.array(new["internal_plus_hopping"])-old["internal_plus_hopping"]-d_work
        assert np.max(abs(residual)) < 1e-10
        new["work_this_leg"] = d_work.tolist()
        work += d_work
        report[name] = old = new
    held = evolve(initial,diag,320)
    report["wait"] = summarize(held,x,r,half)
    phase = report["end"]["order_phase"]-report["wait"]["order_phase"]
    report["excess_loop_phase"] = float(np.angle(np.exp(1j*phase)))
    report["net_loop_work"] = work.tolist()
    disp = np.array(report["out"]["com"])-report["start"]["com"]
    report["position_based_inverse_mass_at_80"] = (2*disp/(FORCE*80**2)).tolist()
    return report


def compute():
    small, large = protocol(37), protocol(49)
    diffs = {}
    for key in ["out","cross","end","wait"]:
        diffs[key] = {field:float(np.max(abs(np.array(large[key][field])-small[key][field])))
                      for field in ["com","velocity","order_in_phase","order_in_quadrature"]}
    assert max(d["order_in_phase"] for d in diffs.values()) < .001
    contrast = large["end"]["order_in_phase"] - large["wait"]["order_in_phase"]
    repetitions = 225
    # Independent +/- preparations in two protocols; each order datum lies in [-1,1].
    failure_bound = 2*math.exp(-repetitions*(contrast/2)**2/4)
    return dict(inputs=dict(v=V,U=U,W=W,force=FORCE,sigma_K=SIGMA,relative_preparation_cutoff=15,
                            realspace_half_widths=[37,49],principle="open two-coordinate propagation",
                            stages=[[FORCE,80],[-FORCE,160],[FORCE,80]],reference_time=320),
                larger_box=large,box_size_differences=diffs,
                order_counting=dict(contrast=contrast,preparations_per_protocol=repetitions,
                                    probability_abs_error_above_half_contrast_at_most=failure_bound))


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):
            match(p,q)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=5e-9),(a,b)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    dest = HERE/"independent_results.json"
    check = args.parse_args().check
    data = compute()
    if check:
        match(data,json.loads(dest.read_text(encoding="utf-8")))
        print("3364 two-coordinate finite-box propagation and tagged order checks passed")
    else:
        dest.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n",encoding="utf-8")
