"""One parked mirror carriage, reversible positive clock shutter and a protected qutrit word."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def real(x):
    a = np.asarray(x)
    if a.ndim:
        return [real(y) for y in a]
    return round(float(a.real),9) or 0.


def opnorm(a):
    return np.linalg.norm(a,2)


def propagator(h,t):
    e,u = np.linalg.eigh(h)
    return (u*np.exp(-1j*t*e))@u.conj().T


def cycle(h_free, contact, period, cfg, theta, repeats):
    """Free generator diagonal in the old five-state frame, or its oscillator extension."""
    w = theta/(8*repeats)
    centers = np.asarray(cfg["centers_in_quarter_dimer_periods"])*period/4
    end = cfg["macrocycle_in_quarter_dimer_periods"]*period/4
    pulse = propagator(np.diag(h_free)+contact,w)
    out = np.eye(len(h_free),dtype=complex)
    time = 0.
    for center in centers:
        pause = center-w/2-time
        assert pause>=0
        out = pulse@(np.exp(-1j*pause*h_free)[:,None]*out)
        time = center+w/2
    return np.linalg.matrix_power(np.exp(-1j*(end-time)*h_free)[:,None]*out,repeats)


def exact_thermal(cfg, free, edges, target, sigma, thermal, d, freq, n, dim,
                  theta, period, empty):
    # Comoving frame for the same half-period travel strokes as 2332.
    q = sigma/np.sqrt(2*thermal+1)*np.diag(np.sqrt(np.arange(1,dim)),1)
    x,u = np.linalg.eigh(q+q.T)
    nums = np.arange(dim)
    free_all = np.repeat(free,dim)+np.tile(freq*nums,5)
    stores = []
    for location in (-d,d):
        v = np.zeros((len(free_all),len(free_all)),complex)
        for off,edge in zip((location+d,location-d),edges):
            profile = (u*np.exp(-(x+off)**2/2))@u.T
            v += np.kron(edge,profile)
        leg = cycle(free_all,v,period,cfg,theta,n)
        parity = np.tile((-1.)**nums,5)
        stores.append(parity[:,None]*leg*parity)
    final_idle = np.exp(-1j*empty*free_all)
    pop = (thermal/(1+thermal))**nums/(1+thermal)
    tail = float(f"{(thermal/(1+thermal))**dim:.8g}")
    pop /= sum(pop)
    outputs = []
    branch_amplitudes = []
    for i,operators in enumerate((stores,stores[::-1])):
        word = (final_idle[:,None]*(operators[1]@operators[0])).reshape(5,dim,5,dim)
        # Trace amplitude on joint original thermal purification and material Bell partner.
        returned = np.einsum("ajbj,j->ab",word,pop)
        amp = np.vdot(target[i],returned[:,1:4])/3
        branch_amplitudes.append(amp)
        # The EA probe additionally gives a directly observable signed shear on the qutrit.
        ea = word[:,:,1,:]
        echo = 2*np.imag(np.einsum("ij,ij,j->",ea[1].conj(),ea[3],pop))
        outputs.append({"joint_partner_fidelity":real(abs(amp)**2),"signed_Y_AC_from_EA":real(echo)})
    return {"oscillator_dimension":dim,"discarded_initial_thermal_weight":tail,
            "two_stock_coherent_choi_with_original_thermal_partner":real(abs(sum(branch_amplitudes)/2)**2),
            "ordered_14_10":outputs}


def calculate():
    cfg = read(HERE/"inputs.json")
    old = read(HERE/cfg["carriage"])
    receipt = read(HERE/cfg["old_receipt"])
    rank = read(HERE/cfg["old_control"])
    assert rank["ranks_real_skew_then_imaginary_symmetric"]["code"]==[3,5]
    warehouse = runpy.run_path(str((HERE/cfg["carriage"]).with_name("check.py")))
    h0, edges = warehouse["spin_matrices"](old)
    # The original singlet frame diagonalizes the drift; remove floating off-diagonal noise.
    free = np.diag(h0).real.round(10)
    h0 = np.diag(free)
    gap = old["dimer_gap_over_contact"]
    period = 2*np.pi/gap
    freq = 1/old["inverse_mechanical_frequency_in_hbar_over_J"]
    carriage_period = 2*np.pi/freq
    theta = cfg["target_open_time_over_pi"]*np.pi
    m = max(opnorm(a) for a in edges)
    derivative = max(opnorm(h0@a-a@h0) for a in edges)
    sigma = old["thermal_rms_in_contact_widths"]
    d = old["well_distance_in_contact_widths"]
    thermal = old["mechanical_mean_occupation"]
    profile = warehouse["profile_rms_error"]
    geo = m*theta*(profile(0,1,sigma)+profile(2*d,0,sigma))
    commensurate = carriage_period/period
    assert np.isclose(commensurate,1024)
    macro_time = cfg["macrocycle_in_quarter_dimer_periods"]*period/4
    assert [i%4 for i in cfg["centers_in_quarter_dimer_periods"]]==[1,2,3,0,0,3,2,1]
    projected = [v*(free[:,None]==free[None,:]) for v in edges]
    gates = [propagator(v,theta) for v in projected]
    targets = [(gates[1]@gates[0])[:,1:4],(gates[0]@gates[1])[:,1:4]]
    reverse = np.eye(3)[::-1]
    np.testing.assert_allclose(targets[1][1:4,:],reverse@targets[0][1:4,:]@reverse,atol=2.e-13)
    ideal_signed = [2*np.imag(u[1,0].conj()*u[3,0]) for u in targets]
    np.testing.assert_allclose(ideal_signed,[1/np.sqrt(2),0],atol=2.e-13)
    results = []
    for n in cfg["numbers_of_positive_macrocycles"]:
        width = theta/(8*n)
        tick = period/cfg["clock_ticks_per_dimer_period"]
        assert width/tick>=cfg["minimum_open_time_ticks"]-1.e-12
        assert np.isclose(width/(2*tick),round(width/(2*tick)))
        gate_error = theta**3/n**2*(m**3/3+m*derivative/384)
        real_gates = [cycle(free,v,period,cfg,theta,n) for v in edges]
        single_errors = [opnorm(x-y) for x,y in zip(real_gates,gates)]
        assert max(single_errors)<gate_error
        park = n*macro_time
        empty = np.ceil(2*park/carriage_period-1.e-12)*carriage_period-2*park
        duration = 2*carriage_period+2*park+empty
        # Two holds, eight windows/N, two edges/window, both leaf contacts <= 2M.
        jitter = 32*n*2*m*cfg["illustrative_each_edge_jitter_in_hbar_over_J"]
        calibration = duration*cfg["illustrative_total_residual_external_hamiltonian_norm_over_J"]
        eps = 2*(gate_error+geo)+jitter+calibration
        assert eps<1
        row = {"cycles_per_park":n,"gates_per_park":8*n,"shutter_edges_total":32*n,
               "open_width_and_clock_tick_in_hbar_over_J":real([width,tick]),
               "per_park_elapsed_and_last_idle_in_hbar_over_J":real([park,empty]),
               "roundtrip_duration_in_hbar_over_J":real(duration),
               "per_park_protection_bound_and_true_fixed_position_norms":real([gate_error,*single_errors]),
               "per_park_thermal_profile_state_error_bound":real(geo),
               "two_park_jitter_and_other_additive_bounds":real([jitter,calibration]),
               "full_word_joint_vector_error_and_fidelity_lower":real([eps,(1-eps**2/2)**2]),
               "two_branches_ideal_signed_Y_AC":real(ideal_signed),
               "positive_signed_difference_lower_from_conservative_errors":real(ideal_signed[0]-4*eps)}
        if n==cfg["chosen_macrocycles"]:
            direct = [exact_thermal(cfg,free,edges,targets,sigma,thermal,d,freq,n,dim,
                                    theta,period,empty) for dim in cfg["direct_thermal_truncations"]]
            for entry in direct:
                for j,r in enumerate(entry["ordered_14_10"]):
                    assert r["joint_partner_fidelity"]>=row["full_word_joint_vector_error_and_fidelity_lower"][1]
                    assert abs(r["signed_Y_AC_from_EA"]-ideal_signed[j])<=2*eps
            row["finite_oscillator_cross_checks_without_jitter"] = direct
        results.append(row)
    a = 1/np.sqrt(1+sigma**2)
    b = a*np.exp(-(2*d)**2/(2*(1+sigma**2)))
    # For C, the intended AB first-moment coherence vanishes at B, but the other edge is nonzero.
    wrong = (a*edges[0]+b*edges[1])[2,3]
    assert np.isclose(wrong,b/4)
    nodes,weights = np.polynomial.hermite.hermgauss(24)
    mean = sum(weights*np.exp(-(2*d+np.sqrt(2)*sigma*nodes)**2/2))/np.sqrt(np.pi)
    assert abs(mean-b)<1.e-14
    return {"round":2334,"one_contact_norm_and_drift_derivative":real([m,derivative]),
            "old_bare_carriage_peak_energy_in_J":receipt["peak_extra_mean_bare_carriage_energy_in_J"],
            "material_roundtrip_duration_in_original_schedule":receipt["two_contacts_and_carriage_recovery_in_hbar_over_J"],
            "old_1111_cycle_one_park_protection_bound":rank["fixed_gap_return"][-1]["error_bound"],
            "fixed_clock_width_caps_pi_splitting_cycles":int(round(theta/(8*tick*cfg["minimum_open_time_ticks"]))),
            "fixed_park_time_caps_cycles_per_park":int(carriage_period/(2*macro_time)),
            "unreachable_I_and_diag_minus_minus_plus_worst_branch_error_lower":1,
            "weak_exposure_mean_on_off_contact_and_wrong_branch_amplitude_slope_magnitude":real([a,b,wrong]),
            "selected_shutter_gross_absolute_work_ceiling_in_J":real(32*cfg["chosen_macrocycles"]*2*m),
            "practical_checks":results,"new_axioms":0,"measured_in_lab":False}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    verify = parser.parse_args().check
    raw = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out = HERE/"results.json"
    if verify:
        if out.read_bytes()!=raw:
            raise SystemExit("2334 results mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2334",sha256(raw).hexdigest()[:12])
