"""A local conversion acting continuously, with mobile daughters and their field energy."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent


def asymptotic_weight(r, g):
    return 2*r*r / np.sqrt(4*r**4+g**4)


def spectral(r, g):
    radius = np.sqrt(2*r*r + np.sqrt(4*r**4+g**4))
    escaped = asymptotic_weight(r,g)
    pole_weight = (1-escaped)/2
    nodes, weights = np.polynomial.legendre.leggauss(112)
    angle = np.pi*(nodes+1)/2
    x, radial = 2*r*np.cos(angle), 2*r*np.sin(angle)
    measure = g*g*radial**2/(np.pi*(x*x*radial**2 + g**4))
    moments = [np.dot(weights,measure*x**i)*np.pi/2 for i in range(3)]
    # For weak admixture the central spectral peak may be narrow; also check refined uniform grid.
    q = np.pi*(np.arange(65536)+.5)/65536
    xx, rr = 2*r*np.cos(q), 2*r*np.sin(q)
    density = g*g*rr**2 / (xx**2*rr**2+g**4)
    exact_grid = [np.mean(density*xx**i) for i in range(3)]
    assert np.linalg.norm(np.array(exact_grid)-[escaped,0,g*g-2*pole_weight*radius**2])<2e-10
    assert np.allclose(moments,exact_grid,atol=.004)
    return {"relative_hop":r,"two_bound_poles_abs_energy":radius,
            "weight_of_each_bound_pole":pole_weight,"separated_outgoing_weight":escaped,
            "full_input_energy_variance":g*g}


def finite_chain(r, g, tension, time, half_length):
    coords = np.arange(-half_length,half_length+1)
    count = len(coords)+1  # state 0 is the parent, index 1+half_length is the relative origin
    hop = np.zeros((count,count))
    for index in range(1,count-1):
        hop[index,index+1] = hop[index+1,index] = -r
    vertex = np.zeros_like(hop)
    vertex[0,half_length+1]=vertex[half_length+1,0]=g
    field = np.diag(np.r_[0.,tension*abs(coords)])
    h=hop+vertex+field
    e, v = np.linalg.eigh(h)
    state = v@(np.exp(-1j*time*e)*v[0,:])
    prob = abs(state[1:])**2
    energies=[np.vdot(state, term @ state).real for term in (hop,vertex,field)]
    assert abs(sum(energies))<3e-12 and abs(abs(state[0])**2+prob.sum()-1)<3e-12
    assert abs(np.dot(v[0,:]**2,e**2)-g*g)<2e-12
    return {"time":time,"parent_probability":abs(state[0])**2,"pair_at_contact":prob[coords==0][0],
            "pair_one_step_apart":prob[abs(coords)==1].sum(),"pair_at_least_four_apart":prob[abs(coords)>=4].sum(),
            "kinetic_contact_field_energy":energies,"box_endpoint_probability":prob[0]+prob[-1]}


def open_chain_certificate():
    """Drive-free open chain, initially one parent at the centre. All norm bounds are in l2."""
    sites, scale, steps, degree = 97, 2**46, 40, 19
    dimension = sites + sites**2
    diag = np.diag_indices(sites)
    def twice_h(z):
        parent = z[:sites]
        pair = z[sites:].reshape(sites,sites)
        dst = np.empty_like(z)
        dst[:sites] = 2 * pair[diag]
        links = dst[sites:].reshape(sites,sites)
        links.fill(0)
        links[1:,:] -= pair[:-1,:]
        links[:-1,:] -= pair[1:,:]
        links[:,1:] -= pair[:,:-1]
        links[:,:-1] -= pair[:,1:]
        links[diag] += 2 * parent
        return dst
    real = np.zeros(dimension,dtype=np.int64)
    real[sites//2] = scale
    imag = np.zeros_like(real)
    for _ in range(steps):
        term_r, term_i = real.copy(), imag.copy()
        for j in range(1,degree+1):
            assert max(abs(term_r).max(),abs(term_i).max()) <= 4*scale
            term_r, term_i = twice_h(term_i)//(5*j), -twice_h(term_r)//(5*j)
            real += term_r
            imag += term_i
        assert max(abs(real).max(),abs(imag).max()) <= 2*scale
    far = np.abs(np.arange(sites)[:,None]-np.arange(sites)[None,:])>=12
    real_far = real[sites:].reshape(sites,sites)[far]
    imag_far = imag[sites:].reshape(sites,sites)[far]
    square = sum(int(x)**2 for x in real_far) + sum(int(x)**2 for x in imag_far)
    probability = square/scale**2
    tail = math.exp(1.2)*1.2**(degree+1)/math.factorial(degree+1)
    unit_round = math.sqrt(2*dimension)/scale
    err_state = steps*math.exp(steps*tail)*(degree*math.exp(1.2)*unit_round + tail)
    err_probability = (2+err_state)*err_state
    # Positive weak tension changes U by at most T*sigma*(N-1) in operator norm.
    weak_tension = 1/40000
    weak_lower = probability - err_probability - 16*weak_tension*(sites-1)
    assert err_probability<2e-8 and weak_lower>.47
    return {"sites":sites,"duration":16,"each_daughter_hopping":.5,"vertex":1,
            "minimum_separation":12,"zero_tension_far_probability":probability,
            "rigorous_zero_tension_probability_error":err_probability,
            "weak_positive_tension":weak_tension,"weak_tension_far_probability_lower":weak_lower,
            "unit_tension_far_probability_upper":.25}


def run():
    g=1.
    cases=[spectral(r,g) for r in (1.,2.)]
    p=np.linspace(-np.pi,np.pi,32768,endpoint=False)
    localized=np.mean(asymptotic_weight(2*abs(np.cos(p/2)),g))
    half=48
    rows={}
    for tension in (0.,.75):
        rows[str(tension)]=[finite_chain(1.,g,tension,time,half) for time in (.1,1.,3.,6.)]
    assert rows["0.75"][2]["kinetic_contact_field_energy"][2]>.1
    small=finite_chain(1.,g,0.,.025,14)
    short_ratio=small["pair_one_step_apart"]/(.5*g*g*.025**4)
    assert abs(short_ratio-1)<.001
    far=finite_chain(1.,g,0.,6.,60)
    assert abs(far["pair_at_least_four_apart"]-rows["0.0"][-1]["pair_at_least_four_apart"])<1e-11
    flat=finite_chain(0.,g,0.,1.,7)
    assert abs(flat["pair_at_contact"]-np.sin(g)**2)<1e-12 and flat["pair_at_least_four_apart"]<1e-20
    return {"unit_hopping_of_each_daughter":1,"bare_parent_resonant_and_flat":True,"contact_conversion_g":g,
            "infinite_line_cases":cases,"single_localized_seed_far_weight":localized,
            "single_localized_seed_trapped_weight":1-localized,"flat_p_pi_contact_only":flat,
            "finite_relative_chain_at_p_two_pi_over_three":rows,"small_time_leading_ratio":short_ratio,
            "string_tail_upper_bound_at_100_sites_for_R1_sigma075":(2+g)/(.75*100),
            "finite_open_chain_single_local_seed":open_chain_certificate()}


def clean(v):
    if isinstance(v,dict): return {k:clean(value) for k,value in v.items()}
    if isinstance(v,list): return [clean(value) for value in v]
    if isinstance(v,(float,np.floating)): return 0.0 if abs(v)<1e-11 else float(f"{v:.8g}")
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=clean(run())
    path=ROOT/"independent_results.json"
    body=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Saved conversion and field results differ.")
    else:
        path.write_text(body,encoding="utf-8")
    print("2591 independent",hashlib.sha256(body.encode()).hexdigest()[:12])
