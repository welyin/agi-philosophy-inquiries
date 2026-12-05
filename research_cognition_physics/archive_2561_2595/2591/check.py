"""Birth and waiting on a mobile, fixed-total-momentum two-daughter lattice."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def rounded(x):
    return round(float(x), 10)


def relative_h(r, attraction, half):
    h = -r * np.diag(np.ones(2*half), 1)
    h = h + h.T
    h[half,half] = -attraction
    return h


def parent_h(r, attraction):
    # At each p its two-orbital phase can be gauged away once for the entire ramp.
    return np.array([[attraction, 2*r],[2*r,-attraction]])


def evolve(state, matrix, dt):
    e, v = np.linalg.eigh(matrix)
    return v @ (np.exp(-1j*dt*e) * (v.conj().T @ state))


def ramp_sample(r, attraction, half, total_time, steps):
    dt = total_time / steps
    _, vectors = np.linalg.eigh(parent_h(r,attraction))
    parent = vectors[:,0].astype(complex)
    for j in range(steps):
        s = 1 - (j+.5)/steps
        parent = evolve(parent, parent_h(s*r,attraction), dt)
    # Resonant onsite pulse swaps exactly the lower onsite orbital, leaving any parent error.
    daughter = np.zeros(2*half+1, complex)
    daughter[half] = parent[1]
    for j in range(steps):
        s = (j+.5)/steps
        daughter = evolve(daughter, relative_h(s*r,attraction,half), dt)
    e, v = np.linalg.eigh(relative_h(r,attraction,half))
    return abs(np.vdot(v[:,0],daughter))**2, e[0]


def free_window(n, r):
    # The two exterior components of (H-E)psi are needed at the boundaries.
    j = np.arange(1,n+1)
    psi = np.pad(np.sin(np.pi*j/(n+1))**2, 2)
    psi /= np.linalg.norm(psi)
    residual = r*(2*psi[1:-1]-psi[:-2]-psi[2:])
    attained = np.linalg.norm(residual)
    formula = r*(1-math.cos(2*math.pi/(n+1)))*math.sqrt(4*n/(3*(n+1)))
    lower = r*(1-math.cos(math.pi/(2*n)))/math.sqrt(2)
    assert abs(attained-formula)<1e-13 and lower <= attained
    return {"sites":n,"universal_lower_J":rounded(lower),"band_edge_attained_J":rounded(attained)}


def bessel_zero(x):
    total = 1.
    term = 1.
    for j in range(1,80):
        term *= -(x/(2*j))**2
        total += term
    return total


def finite_bound_parent(tb,tc,u,energy):
    m=8
    momenta=2*np.pi*np.arange(m)/m
    shift=np.roll(np.eye(m),1,axis=0)
    spectra=[]
    envelope=[]
    for p in momenta:
        z=tb+tc*np.exp(1j*p)
        h=energy*np.eye(m)-z*shift-z.conjugate()*shift.T
        h[0,0]-=u
        e,v=np.linalg.eigh(h)
        band=v[:,0]
        band*=np.exp(-1j*np.angle(band[0]))
        bare=np.zeros((m+1,m+1),complex)
        bare[0,0]=e[0]
        bare[1:,1:]=h
        coupling=np.zeros_like(bare)
        coupling[1:,0]=band
        coupling[0,1:]=band.conj()
        assert np.linalg.norm(bare@coupling-coupling@bare)<1e-12
        assert abs(np.linalg.norm(coupling[1:,0])-1)<1e-12
        spectra.append(e[0])
        envelope.extend(e)
    hoppings=np.fft.ifft(spectra)
    assert np.max(abs(np.fft.fft(hoppings)-spectra))<1e-12
    d=m*(m+1)
    return {"sites":m,"max_finite_size_shift_vs_infinite_J":rounded(max(
        abs(spectra[j]-(energy-math.hypot(u,2*abs(tb+tc*np.exp(1j*p)))))
        for j,p in enumerate(momenta))),
        "parent_hopping_by_offset_J":[rounded(x.real) for x in hoppings],
        "sufficient_energy_buffer_excursion_J":rounded(max(envelope)-min(envelope)),
        "upper_bound_buffer_levels":d*(d-1)+1}


def calculate():
    doc = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    f, b = doc["free"], doc["bound"]
    tb, tc, energy = f["t_B"], f["t_C"], f["e_B"]+f["e_C"]
    rmax = tb+tc
    u = b["attraction_U"]
    window = [free_window(n, rmax) for n in f["relative_site_counts"]]
    amps, recombination = [], []
    for ppi in f["held_total_p_over_pi"]:
        p = math.pi*ppi
        r = abs(tb+tc*np.exp(1j*p))
        q = np.arange(8192)*2*np.pi/8192
        rel = -2*tb*np.cos(q)-2*tc*np.cos(p-q)
        a = bessel_zero(2*r*f["wait"])
        assert abs(a - np.exp(-1j*rel*f["wait"]).mean()) < 1e-12
        assert abs(np.mean(rel**2)-2*r*r)<1e-12
        amps.append(a)
        recombination.append({"p_over_pi":ppi,"return_amplitude_after_common_phase":rounded(a),
                              "return_probability":rounded(a*a),"energy_variance_J2":rounded(2*r*r)})
    weight = sum(a*a for a in amps)
    m = f["periodic_counterexample_sites"]
    grid = np.arange(m)*2*np.pi/m
    parent_ring = energy-2*tb-2*tc*np.cos(grid)
    free_ring = f["e_B"]-2*tb + f["e_C"]-2*tc*np.cos(grid)
    assert np.allclose(parent_ring, free_ring,rtol=0,atol=1e-14)

    L = b["half_relative_window"]
    p_rows, ramp = [], []
    for ppi in b["ramp_p_over_pi"]:
        p=math.pi*ppi
        r=abs(tb+tc*np.exp(1j*p))
        d=math.hypot(u,2*r)
        rho=2*r/(d+u)
        assert abs(np.linalg.eigvalsh(parent_h(r,u))[0]+d)<1e-13
        tail=2*rho**(2*(L+1))/(1+rho*rho)
        vec=rho**np.abs(np.arange(-L,L+1))
        vec=np.pad(vec/np.linalg.norm(vec), 1)
        defect=np.linalg.norm(relative_h(r,u,L+1)@vec+d*vec)
        norm0=math.sqrt((1-rho**2)/(1+rho**2-2*rho**(2*L+2)))
        assert abs(defect-math.sqrt(2)*r*norm0*rho**L*math.sqrt(1+rho**2))<1e-12
        p_rows.append({"p_over_pi":ppi,"matched_parent_and_pair_energy_J":rounded(energy-d),
                       "continuum_gap_J":rounded(d-2*r),"relative_decay_per_site":rounded(rho),
                       "tail_probability":rounded(tail),"truncated_defect_J":rounded(defect)})
        prob, en = ramp_sample(r,u,b["simulation_relative_half_length"],b["ramp_duration"],b["ramp_steps"])
        finer,_ = ramp_sample(r,u,b["simulation_relative_half_length"],b["ramp_duration"],2*b["ramp_steps"])
        assert abs(en+d)<1e-9 and abs(finer-prob)<3e-4
        ramp.append({"p_over_pi":ppi,"lower_band_return_per_start_fine":rounded(finer),
                     "change_on_doubled_step_count":rounded(abs(finer-prob))})
    v = 2*rmax
    gap = math.hypot(u,v)-v
    bound_constant = 2*v/gap**2 + 7*v*v/gap**3
    return {
        "round":2591,"model_only":True,"free_window_at_p0":window,
        "free_same_site_return":recombination,
        "equal_p_branch_return_probability":rounded(weight/2),
        "conditioned_old_partner_fidelity_raw":rounded(abs(sum(amps))**2/(2*weight)),
        "conditioned_fidelity_after_known_sign_correction":rounded(sum(abs(a) for a in amps)**2/(2*weight)),
        "periodic_exact_q0_counterexample_relative_sites":m,
        "periodic_counterexample_matched_all_momenta":m,
        "bound_pair":p_rows,"two_local_ramps_midpoint_simulation":ramp,
        "finite_bound_counterpart":finite_bound_parent(tb,tc,u,energy),
        "rank_one_uniform_projection_leakage_norm_bound_per_ramp_coefficient":rounded(bound_constant),
        "sufficient_time_in_hbar_per_J_for_each_declared_ramp_tolerance":
            rounded(bound_constant/b["universal_leakage_target_per_ramp"]),
        "maximum_reversible_adiabatic_work_excursion_J":rounded(math.hypot(u,v)-u),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    encoded=(json.dumps(calculate(),indent=2)+"\n").encode()
    output=ROOT/"results.json"
    if parser.parse_args().check:
        if output.read_bytes()!=encoded:
            raise SystemExit("2591 stored results differ")
    else:
        output.write_bytes(encoded)
    print("2591 primary",hashlib.sha256(encoded).hexdigest()[:12])
