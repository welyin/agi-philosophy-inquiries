"""Two independent propagating guides coupled to the finite, photon-resolved joint contact."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def source_data(cfg):
    spec = importlib.util.spec_from_file_location("stationary_contact", HERE / cfg["contact_script"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, json.loads((HERE/cfg["source"]).read_bytes())


def outgoing_green(energy, hopping):
    # After the second momentum is integrated, split the square-root threshold.
    absolute = abs(energy)
    assert 0 < absolute < 4*hopping
    theta = math.acos(1-absolute/(2*hopping))
    nodes, weights = np.polynomial.legendre.leggauss(48)
    u = (nodes+1)/2
    def integrand(width, direction):
        k = theta + direction*width*u*u
        # Factor cos(k)-cos(theta) to avoid subtracting nearly equal numbers.
        endpoint_delta = -4*hopping*np.sin((k+theta)/2)*np.sin((k-theta)/2)
        denominator = np.sqrt(np.abs(endpoint_delta*(4*hopping+endpoint_delta)))
        return float(np.dot(weights, width*u/denominator) / math.pi)
    real = integrand(theta,-1)
    imaginary = -integrand(math.pi-theta,1)
    return complex(math.copysign(real,energy),imaginary)


def stationary(h, energy, hopping, access_ratio=1.):
    # The g1,g1 entrance belongs to the open channel and is kept only once.
    g = outgoing_green(energy,hopping)
    b, inner = h[1:,0],h[1:,1:]
    self_energy = float(b @ np.linalg.solve(energy*np.eye(len(b))-inner,b))
    v = energy+(self_energy-energy)/access_ratio**2
    t = v/(1-g*v)
    s = (1-g.conjugate()*v)/(1-g*v)
    assert abs(abs(s)-1) < 2e-13 and abs(t.imag-g.imag*abs(t)**2)<2e-13
    return {"energy": energy,"local_green_re_im":[g.real,g.imag],"eliminated_vertex":v,
            "T_re_im":[t.real,t.imag],"bright_phase_rad":float(np.angle(s)),
            "bright_abs_Sminus1_over2_squared":abs(s-1)**2/4}


def packet(x, center, halfwidth, k):
    envelope = np.where(abs(x-center)<=halfwidth,np.cos(math.pi*(x-center)/(2*(halfwidth+1))),0)
    wave = envelope*np.exp(1j*k*x)
    return wave/np.linalg.norm(wave)


def flight(h, states, partners, cfg, energy):
    length = cfg["lead_half_length"]
    x = np.arange(-length,length+1)
    side = len(x)
    open_size = side**2
    corner = length*side+length
    k = math.acos(-energy/(4*cfg["J"]))
    right = packet(x,-cfg["packet_center_offset"],cfg["packet_halfwidth"],k)
    left = packet(x,cfg["packet_center_offset"],cfg["packet_halfwidth"],-k)
    wave = np.r_[np.outer(right,left).ravel(), np.zeros(len(h)-1)]
    hop = cfg["J"]
    center = np.r_[corner, np.arange(open_size,len(wave))]
    def apply(vector):
        out = np.zeros_like(vector)
        mat = vector[:open_size].reshape(side,side)
        dst = out[:open_size].reshape(side,side)
        dst[1:,:] -= hop*mat[:-1,:]
        dst[:-1,:] -= hop*mat[1:,:]
        dst[:,1:] -= hop*mat[:,:-1]
        dst[:,:-1] -= hop*mat[:,1:]
        out[center] += h @ vector[center]
        return out
    start_energy = float(np.vdot(wave,apply(wave)).real)
    groups = []
    signed_p = partners[:,3]-partners[0,3]
    join = cfg["taylor_step"]
    steps = {round(t/join):t for t in cfg["times"]}
    assert all(abs(n*join-t)<1e-12 for n,t in steps.items())
    norm_bound = 4*hop+np.linalg.norm(h,2)
    r = (join*norm_bound)**(cfg["taylor_order"]+1)/math.factorial(cfg["taylor_order"]+1)
    for count in range(1,max(steps)+1):
        term = wave.copy()
        summed = wave.copy()
        for order in range(1,cfg["taylor_order"]+1):
            term = (-1j*join/order)*apply(term)
            summed += term
        wave = summed
        if count not in steps:
            continue
        probabilities = abs(wave[:open_size].reshape(side,side))**2
        local = abs(wave[center])**2
        assert abs(np.vdot(wave, wave)-1)<1e-10
        assert abs(np.vdot(wave,apply(wave)).real-start_energy)<1e-9
        groups.append({"time":steps[count],"both_crossed":float(probabilities[x>0][:,x<0].sum()),
                       "both_on_source_sides":float(probabilities[x<0][:,x>0].sum()),
                       "captured_internal":float(local[1:].sum()),"four_negative_photons":float(local[states.index((1,1))]),
                       "support_mean_kick":float(signed_p@local),
                       "total_state_error_bound":float(math.expm1(count*math.log1p(r)))})
    return {"nominal_energy":energy,"actual_mean_energy":start_energy,"groups":groups}


def calculate(cfg):
    module,old = source_data(cfg)
    result = {}
    largest = 0.
    for name in ("hard","separate","harmonic"):
        states,h,partners,_ = module.build(2,name,old)
        assert states[0] == (0,0)
        h -= np.eye(len(h))*h[0,0]
        largest = max(largest,4*cfg["J"]+np.linalg.norm(h,2))
        anchor = np.linalg.eigvalsh(h)[0]
        assert abs(stationary(h,anchor,cfg["J"])["eliminated_vertex"]-anchor)<1e-12
        control = cfg["joint_access_hop_ratio_control"]
        result[name] = {"ground_energy_training":anchor,
                        "anchor_phases":[stationary(h,anchor,cfg["J"],g)["bright_phase_rad"] for g in (1.,control)],
                        "access_control":[stationary(h,e,cfg["J"],control) for e in cfg["incident_energies"]],
                        "stationary":[stationary(h,e,cfg["J"]) for e in cfg["incident_energies"]],
                        "finite_flights":[flight(h,states,partners,cfg,e) for e in cfg["finite_pair_energies"]]}
    sampling = math.sqrt(math.log(2*cfg["simultaneous_probability_budget"]/cfg["family_failure"])/
                         (2*cfg["launches_per_row"]))
    budget = 2*max(cfg["times"])*cfg["operator_error"]+2*largest*cfg["clock_error"]+cfg["io_event_error_total"]+sampling
    return {"layouts":result,"max_joint_operator_norm_bound":largest,"worst_finite_probability_halfwidth":budget,
            "simultaneous_sampling_halfwidth":sampling}


def compare(actual,reference):
    if isinstance(actual,dict):
        assert actual.keys()==reference.keys()
        for key in actual:
            compare(actual[key],reference[key])
    elif isinstance(actual,list):
        assert len(actual)==len(reference)
        for x,y in zip(actual,reference):
            compare(x,y)
    else:
        assert math.isclose(actual,reference,rel_tol=3e-10,abs_tol=5e-12),(actual,reference)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=cli.parse_args()
    data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        compare(data,json.loads(path.read_bytes()))
        print("2941: retarded scattering, flux and finite incoming two-cargo detection verified.")
