"""Fermion-pair loading and a full two-coordinate ring transport calculation."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")


def propagate(n=64, J=1., U=12., pair_hopping=3., time=3., distance=13):
    # In the coordinate basis (x_up, y_down), r=x-y. Fourier transform in y.
    # Do not project away configurations in which the two leaves separate.
    steps, degree = 24, 32
    endpoint = [0j]*n
    norm_error = 0.
    for mode in range(n):
        momentum = 2*math.pi*mode/n
        plus = -J*(1+cmath.exp(1j*momentum))
        minus = plus.conjugate()
        site_energy = U-2*pair_hopping*math.cos(momentum)
        state = [1.+0j] + [0j]*(n-1)
        for _ in range(steps):
            total = list(state)
            term = state
            for order in range(1, degree+1):
                old = term
                scale = -1j*time/(steps*order)
                term = [scale*(plus*old[i-1]+minus*old[(i+1)%n]) for i in range(n)]
                term[0] += scale*site_energy*old[0]
                total = [x+y for x, y in zip(total, term)]
            state = total
        norm_error = max(norm_error, abs(sum(abs(x)**2 for x in state)-1))
        phase = cmath.exp(1j*distance*momentum)/n
        endpoint = [x+phase*y for x,y in zip(endpoint,state)]
    # Truncated Taylor approximation in exact arithmetic, separate from float diagnostics.
    radius = (4*J + 2*abs(pair_hopping) + abs(U))*time/steps
    remainder = math.exp(radius)*radius**(degree+1)/math.factorial(degree+1)
    global_bound = steps*remainder*math.exp(steps*remainder)
    assert norm_error < 1e-12 and global_bound < 1e-18
    return abs(endpoint[0])**2, sum(abs(z)**2 for z in endpoint), norm_error, global_bound


def beam_splitter_row(transfer):
    # Orbital-independent spin labels. Antisymmetrize the two output amplitudes.
    stay = math.sqrt(1-transfer)
    hop = 1j*math.sqrt(transfer)
    # Rows of the one-body map giving target orbitals up/down. Columns are
    # source modes a-up,a-down,b-up,b-down.
    up = [hop,0j,stay,0j]
    down = [0j,hop,0j,stay]
    return [up[i]*down[j]-up[j]*down[i] for i in (0,1) for j in (2,3)]


def run():
    p, single, norm_error, tail = propagate()
    assert abs(p-.032056451) < 1e-8
    singlet = (0., 1/math.sqrt(2), -1/math.sqrt(2), 0.)
    triplet = (0., 1/math.sqrt(2), 1/math.sqrt(2), 0.)
    for T in (.1,.37,.5,.8):
        row = beam_splitter_row(T)
        assert abs(abs(sum(x*y for x,y in zip(row,singlet)))**2-2*T*(1-T)) < 1e-14
        assert abs(sum(x*y for x,y in zip(row,triplet))) < 1e-14

    loading = .5
    signal = p*loading
    # Two initially independent Bell pairs give old memories weight 1/4 in P_s.
    ideal_click = signal/4
    eta, dark = .9,.002
    registered = dark+(eta-dark)*ideal_click
    posterior = (dark/4+(eta-dark)*ideal_click)/registered
    false_threshold = 2*eta*ideal_click/(1+2*ideal_click)
    assert 0 < dark < false_threshold and posterior > .5
    # Independent evaluation via the four Bell sectors, including all no-pair histories.
    bell_weights = [(.25*(eta*signal+dark*(1-signal)))] + [dark/4]*3
    assert abs(sum(bell_weights)-registered) < 1e-15
    assert abs(bell_weights[0]/sum(bell_weights)-posterior) < 1e-13
    # Chalopin et al. Fig. 2, fitted population-cycle frequency, separate setting.
    frequency, frequency_sd = 1261., 1.
    quarter_us = 1e6/(4*frequency)
    return {
        "ring": {"sites":64,"separation":13,"J":1,"U":12,"P_with_negative_edge":3,
                 "time_hbar_over_J":3,"doublon_at_13":p,"one_named_leaf_at_13":single,
                 "maximum_fiber_norm_defect":norm_error,"bound_on_series_error":tail},
        "new_run_full_denominator": {"bright":signal,"dark_triplet":0.,
             "opposite_product":signal/2,"old_two_Bell_probability":ideal_click,
             "equiprobable_one_bit_correct":.5+signal/2,
             "old_memory_fidelity_if_true_pair":1.,"one_old_ref_to_arbitrary_receiver_qubit":.25},
        "readout_design_not_experimental": {"efficiency":eta,"false_probability":dark,
             "registered_Bell_run":registered,"old_memory_conditional_fidelity":posterior,
             "critical_false_probability":false_threshold,
             "registered_message_contrast":(eta-dark)*signal},
        "published_single_well_calibration": {"population_frequency_Hz":frequency,
             "frequency_fit_sd_Hz":frequency_sd,"ideal_quarter_cycle_us":quarter_us,
             "linearized_sd_us":quarter_us*frequency_sd/frequency,
             "relative_loading_loss_at_one_spectral_sd":
             math.sin(math.pi*frequency_sd/(2*frequency))**2},
    }


def canonical(obj):
    if isinstance(obj,dict):
        return {k:canonical(v) for k,v in obj.items()}
    return float(f"{obj:.11g}") if isinstance(obj,float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(canonical(run()),indent=2)+"\n").encode()
    if args.check:
        if RESULT.read_bytes() != data:
            raise SystemExit("independent results differ")
    else:
        RESULT.write_bytes(data)
    print("PASS "+hashlib.sha256(data).hexdigest()[:12])
