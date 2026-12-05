"""A time-independent one-site scatterer and two separated finite material packets."""
import argparse
import hashlib
import json
from math import acos, acosh, ceil, exp, log, pi, sinh, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def num(x):
    return round(float(x), 9) + 0.0


def scattering(total, cfg):
    """Flux-normalized reflection/transmission and all open stop channels."""
    hop, gap, g = cfg["hop_J"], cfg["stop_gap"], cfg["attraction_g"]
    p = cfg["contact_ground_weight"]
    energies = np.array([total, total-gap])
    open_indices = np.flatnonzero((energies > 0) & (energies < 4*hop))
    velocity = np.sqrt(energies[open_indices]*(4*hop-energies[open_indices]))
    greens = np.empty(2, dtype=complex)
    greens[open_indices] = -1j/velocity
    for i in set(range(2))-set(open_indices):
        e = energies[i]
        greens[i] = np.sign(e-2*hop)/sqrt(e*(e-4*hop))
    weights = np.array([p,1-p])
    reduced = np.sqrt(weights[open_indices]/velocity)
    reflected = 1j*g*np.outer(reduced,reduced)/(1+g*(weights@greens))
    transmitted = np.eye(len(velocity))+reflected
    both = np.block([[reflected,transmitted],[transmitted,reflected]])
    np.testing.assert_allclose(both.conj().T@both, np.eye(len(both)), atol=1e-13)
    return reflected, transmitted


def flip(total, cfg):
    r,t = scattering(total,cfg)
    return abs(r[0,1])**2+abs(t[0,1])**2


def asymptotic(cfg):
    gap = cfg["stop_gap"]
    total = cfg["write_kinetic_energy"]
    assert total == cfg["read_kinetic_energy"]+gap
    r,t = scattering(total,cfg)
    up = abs(r[1,0])**2+abs(t[1,0])**2
    down = flip(total,cfg)
    np.testing.assert_allclose([up,down],[1/9,1/9])
    below,_ = scattering(cfg["read_kinetic_energy"],cfg)
    half = cfg["kinetic_window_half_width"]
    vmin = sqrt(3-2*half-half**2)
    vmax = sqrt(3+2*half-half**2)
    low = (4/9)/(vmax**2*(1+1/vmin**2))
    high = (4/9)/(vmin**2*(1+1/vmax**2))
    for energy in np.linspace(total-half,total+half,41):
        assert low<=flip(energy,cfg)<=high
    mixture = [flip(2.0001,cfg),flip(3.0,cfg)]
    correlated = np.mean(np.square(mixture))
    independent = np.mean(mixture)**2
    assert correlated>independent
    # Flux distribution, with both integrals on their physically open incident bands.
    beta = log(2.5)/gap
    nodes, weights = np.polynomial.legendre.leggauss(64)
    angle = (nodes+1)*pi/2
    kin = 1-np.cos(angle)
    measures = weights*pi/2*np.sin(angle)
    rate_up = sum(w*exp(-beta*(e+gap))*flip(e+gap,cfg) for w,e in zip(measures,kin))
    rate_down = sum(w*exp(-beta*e)*flip(e+gap,cfg) for w,e in zip(measures,kin))
    norm = (1-exp(-4*cfg["hop_J"]*beta))/beta
    np.testing.assert_allclose(rate_up/rate_down,2/5)
    return {
        "one_sided_incidence_flip_each_exit":num(up/2),
        "write_deposit_probability":num(up),"reverse_release_probability":num(down),
        "two_packet_high_probability":num(up*down),
        "per_two_independent_ready_roots_before_other_losses":num((3/8)**2*up*down),
        "mean_write_kinetic_change":num(-gap*up),"mean_read_kinetic_change":num(gap*up*down),
        "mean_final_stop_energy":num(gap*up*(1-down)),
        "low_probe_elastic_reflection_from_ground":num(abs(below[0,0])**2),
        "uniform_bounds_flip":[num(low),num(high)],
        "uniform_bounds_two_packet_high":[num(low**2),num(high**2)],
        "two_energy_mixture_flip":list(map(num,mixture)),
        "two_energy_mixture_independent_high":num(independent),
        "two_energy_mixture_common_energy_draw_high":num(correlated),
        "boltzmann_flux_up_down_per_arrival":[num(rate_up/norm),num(rate_down/norm)],
        "boltzmann_flux_stationary_excited":num(rate_up/(rate_up+rate_down))
    }


def finite_packets(cfg):
    setup = cfg["finite_chain"]
    radius = setup["half_length_sites"]
    x = np.arange(-radius,radius+1)
    n = len(x)
    hop, gap, g = cfg["hop_J"], cfg["stop_gap"], cfg["attraction_g"]
    p = cfg["contact_ground_weight"]
    u = np.sqrt([p,1-p])
    projector = np.outer(u,u)
    space = np.arange(1,n+1)
    sine = np.sqrt(2/(n+1))*np.sin(pi*np.outer(space,space)/(n+1))
    kinetic = 2*hop*(1-np.cos(pi*space/(n+1)))
    clock = setup["elapsed_hbar_per_J"]
    # The finite Hermitian spectrum is contained in [-g,4J+gap].
    middle = (4*hop+gap-g)/2
    scale = (4*hop+gap+g)/2
    order = ceil(scale*clock)+setup["extra_polynomial_terms"]
    grid = setup["cosine_grid"]
    angle = 2*pi*np.arange(grid)/grid
    coefficients = np.fft.fft(np.exp(-1j*scale*clock*np.cos(angle)))/grid
    eta = acosh((order+1)/(scale*clock))
    tail = 2*exp(scale*clock*sinh(eta)-(order+1)*eta)/(1-exp(-eta))
    assert grid>2*(order+1) and tail<1e-20

    def hamiltonian(state):
        out = (2*hop)*state.copy()
        out[1] += gap*state[1]
        out[:,1:] -= hop*state[:,:-1]
        out[:,:-1] -= hop*state[:,1:]
        out[:,radius] -= g*projector@state[:,radius]
        return out

    def scaled(state):
        return (hamiltonian(state)-middle*state)/scale

    def propagate(energy,stop):
        k = acos(1-energy/(2*hop))
        packet = np.exp(-((x-setup["launch_site"])/(2*setup["rms_width_sites"]))**2+1j*k*x)
        packet /= np.linalg.norm(packet)
        start = np.zeros((2,n),dtype=complex)
        start[stop] = packet
        previous = start
        current = scaled(start)
        out = coefficients[0]*previous+2*coefficients[1]*current
        for j in range(2,order+1):
            previous,current = current,2*scaled(current)-previous
            out += 2*coefficients[j]*current
        out *= np.exp(-1j*middle*clock)
        np.testing.assert_allclose(np.vdot(out,out),1.,atol=2e-12,rtol=0)
        defect = abs(np.vdot(out,hamiltonian(out))-np.vdot(start,hamiltonian(start)))
        assert defect<1e-10
        return out

    writer = propagate(cfg["write_kinetic_energy"],0)
    # Partial trace over the entire first packet; no intermediate measurement or reset.
    density = writer@writer.conj().T
    data = [propagate(cfg["read_kinetic_energy"],i) for i in range(2)]
    high_basis = sine[kinetic>2*hop+1e-12,:]
    high_parts = [(v@high_basis.T).ravel() for v in data]
    effect = np.array([[np.vdot(left,right) for right in high_parts] for left in high_parts])
    probability = np.trace(effect@density).real
    near = np.abs(x)<=setup["near_scatterer_abs_sites"]
    max_site = max(np.sum(abs(v[:,radius])**2) for v in [writer,*data])
    assert max_site < 5e-10
    assert abs(probability-1/81)<.0003 and effect[0,0].real<1e-8
    return {"finite_sites":n,"polynomial_order":order,"ideal_tail_below_1e_minus20":True,
            "write_stop_excited":num(density[1,1].real),"write_stop_coherence_abs":num(abs(density[0,1])),
            "read_high_from_cold":num(effect[0,0].real),"read_high_from_excited":num(effect[1,1].real),
            "read_high_after_unread_writer":num(probability),
            "write_near_contact_probability":num(np.sum(abs(writer[:,near])**2)),
            "max_read_near_contact_probability":num(max(np.sum(abs(v[:,near])**2) for v in data))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    settings=json.loads((HERE/"inputs.json").read_bytes())
    result={"stationary":asymptotic(settings),"finite_open_ends":finite_packets(settings)}
    data=(json.dumps(result,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("two physical collisions disagree with frozen output")
    else:
        target.write_bytes(data)
    print("2088 material flip and next-packet kinetic energy",hashlib.sha256(data).hexdigest()[:12])
