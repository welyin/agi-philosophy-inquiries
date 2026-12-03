"""A common oscillator converts the actual two inventories to two orders of spin exchange."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def rounded(x):
    v = np.asarray(x, dtype=float).round(10)
    return np.where(v == 0., 0., v).tolist()


def spin_matrices(cfg):
    code = runpy.run_path(str(HERE / cfg["material"]))["physical_basis"]()
    def swap(left, right):
        perm = np.eye(64).reshape((2,)*6+(64,)).swapaxes(left, right).reshape(64, 64)
        return code.conj().T@perm@code
    gap = cfg["dimer_gap_over_contact"]
    h0 = gap*sum((np.eye(5)+swap(i,i+1))/2 for i in (0,2,4))
    edges = [swap(i,j)/2-np.eye(5)/4 for i,j in ((0,2),(2,4))]
    np.testing.assert_allclose(h0, np.diag([0,2*gap,2*gap,2*gap,3*gap]), atol=1e-12)
    return h0, edges


def propagator(h, t):
    energy, vectors = np.linalg.eigh(h)
    return (vectors*np.exp(-1j*t*energy))@vectors.conj().T


def profile(distance):
    return math.exp(-distance**2/2)


def profile_rms_error(offset, target, sigma):
    def moment(power):
        variance = 1 + power*sigma**2
        return math.exp(-power*offset**2/(2*variance))/math.sqrt(variance)
    return math.sqrt(max(0., moment(2)-2*target*moment(1)+target**2))


def parent_probability(left, right, out_left):
    amplitude = sum((-1)**(right-(out_left-j))*math.comb(left,j)*math.comb(right,out_left-j)
                    for j in range(left+1) if 0 <= out_left-j <= right)
    n = left+right
    norm = math.factorial(out_left)*math.factorial(n-out_left)
    norm /= 2**n * math.factorial(left)*math.factorial(right)
    return amplitude**2*norm


def ideal_word(stock, d, h0, edges, t, cfg):
    w, r = stock
    signed = (r-cfg["ratio_of_work_to_radiation_force"]*w)/cfg["selected_force_units"]
    word = np.eye(5, dtype=complex)
    errors = []
    for sign in (-1,1):
        location = sign*signed*d
        offsets = [location+d, location-d]
        targets = [float(abs(x)<1e-10) for x in offsets] if abs(signed)==1 else [profile(x) for x in offsets]
        h = h0 + sum(j*edge for j,edge in zip(targets,edges))
        word = propagator(h,t)@word
        errors.append(.75*t*sum(profile_rms_error(x,j,cfg["thermal_rms_in_contact_widths"])
                                for x,j in zip(offsets,targets)))
    p = abs(word[3,1])**2
    err = sum(errors)
    low = max(0., max(0.,math.sqrt(p)-err)**2, 1-(math.sqrt(max(0.,1-p))+err)**2)
    high = min(1., (math.sqrt(p)+err)**2, 1-max(0., math.sqrt(max(0.,1-p))-err)**2)
    return signed, word, err, [low,high]


def simulate(cfg, signed, d, h0, edges, dim):
    """Exact truncated propagators in the comoving frame; no large coherent Fock displacement."""
    thermal_mean = cfg["mechanical_mean_occupation"]
    sigma = cfg["thermal_rms_in_contact_widths"]
    x0 = sigma/math.sqrt(2*thermal_mean+1)
    x = x0*np.diag(np.sqrt(np.arange(1,dim)),1)
    pos, grid = np.linalg.eigh(x+x.T)
    steps = np.arange(dim)
    freq = 1/cfg["inverse_mechanical_frequency_in_hbar_over_J"]
    t = cfg["each_hold_in_hbar_over_J"]
    drift = np.kron(np.eye(5),np.diag((-1.)**steps))
    assert abs(cfg["dimer_gap_over_contact"]/(2*freq)-round(cfg["dimer_gap_over_contact"]/(2*freq))) < 1e-10
    unit = np.eye(5*dim, dtype=complex)
    for sign in (-1,1):
        location = sign*signed*d
        h = np.kron(h0,np.eye(dim))+np.kron(np.eye(5),np.diag(freq*steps))
        for offset, edge in zip((location+d, location-d), edges):
            sampled = np.exp(-(pos+offset)**2/2)
            h += np.kron(edge,(grid*sampled)@grid.T)
        unit = drift@propagator(h,t)@drift@unit
    remaining = (math.ceil(2*t*freq/(2*np.pi))*2*np.pi/freq)-2*t
    phase = np.exp(-1j*remaining*freq*steps)
    unit = np.kron(propagator(h0,remaining),np.diag(phase))@unit
    population = (thermal_mean/(1+thermal_mean))**steps/(1+thermal_mean)
    thermal_tail = 1-population.sum()
    population /= population.sum()
    block = unit.reshape(5,dim,5,dim)[:,:,1,:]
    detected = np.einsum("sij,j,sij->s",block.conj(),population,block).real
    # Project the mechanical mode AND its original purification partner back together.
    amplitudes = np.einsum("sjj,j->s",block,population)
    return [*detected, float(np.sum(abs(amplitudes)**2)), max(0.,float(thermal_tail))]


def calculate():
    cfg = read("inputs.json")
    paths = read(cfg["inventory"])["daughter_parent_work_radiation_closed_paths"]
    stocks = [path[3][1:] for path in paths]
    assert stocks == [[2,14],[6,10]]
    main = read(cfg["contact"])
    h0, edges = spin_matrices(cfg)
    t, d = cfg["each_hold_in_hbar_over_J"], cfg["well_distance_in_contact_widths"]
    np.testing.assert_allclose([main["gap_d_over_J"],main["Jt_over_hbar_per_pulse"]],
                               [cfg["dimer_gap_over_contact"], t], atol=1e-10, rtol=0)
    sigma, thermal = cfg["thermal_rms_in_contact_widths"], cfg["mechanical_mean_occupation"]
    k = cfg["inverse_mechanical_frequency_in_hbar_over_J"]
    probabilities = [parent_probability(2,6,j) for j in range(9)]
    np.testing.assert_allclose(sum(probabilities),1.)
    rows = []
    for index,stock in enumerate(stocks+[[4,12]]):
        signed, word, err, limits = ideal_word(stock,d,h0,edges,t,cfg)
        p = abs(word[3,1])**2
        if index < 2:
            order = ("AB_then_BC","BC_then_AB")[index]
            assert abs(main["orders"][order]["EA_to_EC_probability"]-p)<1e-7
        convergence = [simulate(cfg,signed,d,h0,edges,m) for m in cfg["numerical_oscillator_dimensions"]]
        final = convergence[-1]
        np.testing.assert_allclose(convergence[-2][:-1],final[:-1],atol=1e-8,rtol=0)
        assert limits[0]-1e-10 <= final[3] <= limits[1]+1e-10
        rows.append({"work_and_radiation":stock,"first_position_over_d":-signed,
                     "ideal_EA_to_EC":rounded(p),"two_contact_state_error_bound":rounded(err),
                     "certified_population_interval":rounded(limits),
                     "truncated_material_populations_v_EA_EB_EC_T":rounded(final[:5]),
                     "truncated_purified_carriage_return":rounded(final[5]),
                     "truncation_runs_EC":rounded([row[3] for row in convergence]),
                     "omitted_initial_thermal_weight":rounded([row[6] for row in convergence])})
    scale = (2*thermal+1)*(d/sigma)**2/4
    extra_t = math.ceil(2*t/(2*np.pi*k))*2*np.pi*k-2*t
    def extra_position(w, r):
        return -w*r*(w-2)*(w-6)/192
    assert all(extra_position(w,r)==0 for w,r in stocks)
    assert all(extra_position(i,0)==extra_position(0,i)==0 for i in range(17))
    assert extra_position(4,12)==1
    min_middle_difference = (rows[0]["certified_population_interval"][0]
                             - rows[2]["certified_population_interval"][1])
    return {"round":2332, "branches":rows, "balanced_parent_probabilities_for_work_0_to_8":rounded(probabilities),
            "middle_stock_preparation_probability":rounded(probabilities[4]),
            "middle_stock_joint_EC_rate_difference_per_ready_parent_lower":rounded(
                probabilities[4]*min_middle_difference - 2e-10),
            "peak_extra_mean_bare_carriage_energy_in_J":rounded(scale/k),
            "one_leg_extra_bare_energy_times_duration_in_hbar":rounded(scale*np.pi),
            "two_contacts_and_carriage_recovery_in_hbar_over_J":rounded(4*np.pi*k+2*t+extra_t),
            "new_measurement":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if verify:
        if raw!=path.read_bytes():
            raise ValueError("2332 result mismatch")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2332",hashlib.sha256(raw).hexdigest()[:12])
