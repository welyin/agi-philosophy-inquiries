"""Read a real final heat ledger and restore the seed through the actual paid terminal energy shells."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import atan, cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
SPEC = spec_from_file_location("heat_source", HERE / CFG["actual_thermal_contact"])
H = module_from_spec(SPEC)
SPEC.loader.exec_module(H)
OLD = json.loads((HERE / CFG["archived_thermal_predictions"]).read_bytes())
CLOCK = json.loads((HERE / CFG["clock_data"]).read_bytes())
N = np.array([1., 0.])
J = np.array([0., 1.])
X = np.array([[0., 1.], [1., 0.]])
I = np.eye(2)


def histories(h, stock):
    j0, n, receiver = stock
    cols = []
    for root in range(2):
        first, second = H.TREE.word(1, root)
        ok, j, w, r, _ = H.transaction(first, j0, n, receiver)
        assert ok
        end = {}
        for mid, heat, amplitude in H.contact(j, h, 0.):
            ok, jf, wf, rf, _ = H.transaction(second, mid, w, r)
            assert ok and rf == receiver+14
            assert jf*jf+wf+heat == n-8+h
            end[(jf, wf, rf, heat)] = amplitude
        cols.append(end)
    no_jump = (1, n-9, receiver+14, h)
    if h >= H.ACTIVE:
        assert all(col == {no_jump: 1} for col in cols)
        return None
    low = h%6 < 3
    sign = 1 if low else -1
    jumped = (0, n-8-3*sign, receiver+14, h+3*sign)
    matrix = np.array([[col.get(row, 0.) for col in cols] for row in (no_jump, jumped)])
    # A real temporary reverse transaction plus forward transaction addresses both endpoints.
    role = 1 if low else 0
    pre_work = n-(7 if low else 6)
    pre_rad = receiver+(6 if low else 8)
    for terminal, pre_j in zip((no_jump, jumped), ((2,1) if low else (-1,-2))):
        assert H.transaction(role,pre_j,pre_work,pre_rad)[1:4] == terminal[:3]
        assert pre_j**2+terminal[3] == (4 if low else 1)+h
    return sign, matrix


def analysis_matrix(theta, positive, scheme):
    if scheme == "no_processing":
        return I
    if scheme == "half_contact":
        return cos(theta/2)*I+1j*sin(theta/2)*X
    # Detector preimages are orthonormal; row 1 is the detector for true final heat exchange.
    c, s = cos(theta), sin(theta)
    p = s*s/2
    phi = atan(c)
    chi = np.array([sqrt(p), np.exp(1j*phi)*sqrt(1-p)])
    other = np.array([sqrt(1-p), -np.exp(1j*phi)*sqrt(p)])
    basis = np.column_stack((other, chi))
    if not positive:
        basis = np.diag([1.,-1.]) @ basis.conj()
    quarter_phase = np.diag([1.,1j])
    repulsed_contact = sqrt(1-p)*I-1j*sqrt(p)*X
    source_phase = -phi if positive else phi+pi
    built = quarter_phase @ repulsed_contact @ quarter_phase.conj().T @ np.diag([1,np.exp(1j*source_phase)])
    assert np.allclose(built,basis.conj().T)
    return built


def evaluate(scheme, stock):
    weights = H.gibbs(H.ACTIVE-1, H.RATIO)
    root_tables = np.zeros((2,3))
    phase_by_indicator = np.zeros(2,complex)
    density = np.zeros(H.TOP+1)
    coherence_before = np.zeros((2,2),complex)
    for h, weight in enumerate(weights):
        sign, path_matrix = histories(h,stock)
        analyzer = analysis_matrix(H.ANGLE, sign==1, scheme)
        assert np.allclose(analyzer.conj().T @ analyzer,I)
        amplitudes = analyzer @ path_matrix
        for outcome, row in enumerate(amplitudes):
            ix = (0 if sign==1 else 2) if outcome else 1
            probs = abs(row)**2
            root_tables[:,ix] += float(weight)*probs
            density[h+(sign*3 if outcome else 0)] += float(weight)*np.mean(probs)
            phase_by_indicator[outcome] += float(weight)*row[0]*row[1].conjugate()
            if scheme != "no_processing":
                assert np.isclose(probs[0],probs[1])
            coherence_before += float(weight)*np.outer(row,row.conj())
    assert np.allclose(np.diag(coherence_before),1)
    fidelity = (1+sum(abs(phase_by_indicator)))/2
    levels = np.arange(len(density))
    available = np.dot(levels,density) - np.dot(levels, sorted(density,reverse=True))
    return root_tables, fidelity, available


def marked_optimization(theta, marker):
    # Root-dependent joint state on accessible N/J and unobserved old marker.
    c,s = cos(theta),sin(theta)
    marker_state = np.array([marker, sqrt(max(0.,1-abs(marker)**2))])
    active = np.kron(c*N,N)-1j*s*np.kron(J,marker_state)
    idle = np.kron(N,N)
    cross = (active.reshape(2,2) @ idle.reshape(2,2).conj().T)
    bound = sum(np.linalg.svd(cross,compute_uv=False))
    assert np.isclose(bound,sqrt(c*c+s*s*abs(marker)**2))
    # Two projectors give the bound: align the jump phase, then undo half the effective angle.
    angle = np.arctan2(s*abs(marker),c)
    rotate = cos(angle/2)*I+1j*sin(angle/2)*X
    measurement = rotate @ np.diag([1,np.exp(-1j*np.angle(marker))])
    measured = np.diag(measurement @ cross @ measurement.conj().T)
    assert np.isclose(sum(abs(measured)),bound)
    return (1+bound)/2


def preserve_heat_after_marker(theta, marker, p):
    """Two final energy outcomes, no extra outcome randomizer; keep the same p for either root."""
    c,s = cos(theta),sin(theta)
    magnitude = abs(marker)
    limit = c*magnitude/sqrt(s*s+c*c*magnitude*magnitude)
    if abs(1-2*p) > limit+1e-12:
        return None
    phase_sine = (1-2*p)*s/(2*c*magnitude*sqrt(p*(1-p))) if magnitude else 0.
    phi = np.angle(marker)+np.arcsin(np.clip(phase_sine,-1,1))
    basis = np.array([[sqrt(1-p),sqrt(p)],
                      [-np.exp(1j*phi)*sqrt(p),np.exp(1j*phi)*sqrt(1-p)]])
    coherent = np.array([c,-1j*s*marker])
    lost_weight = s*s*(1-magnitude**2)
    active_density = np.outer(coherent,coherent.conj())+lost_weight*np.outer(J,J)
    assert np.allclose(np.diag(basis.conj().T @ active_density @ basis),[1-p,p])
    cross = basis.conj().T @ np.outer(coherent,N) @ basis
    best = (1+sum(abs(np.diag(cross))))/2
    formula = (1+sqrt(p*(p-(1-p)*lost_weight))+sqrt((1-p)*(1-p-p*lost_weight)))/2
    assert np.isclose(best,formula)
    return best


def run():
    data = {}
    for scheme in ("no_processing","half_contact","match_old_heat"):
        table,fidelity,work = evaluate(scheme,CFG["stock"])
        data[scheme] = {"heat_plus_zero_minus_for_roots0_1":np.round(table,10).tolist(),
                        "balanced_source_heat":np.round(table.mean(axis=0),10).tolist(),
                        "active_heat_receiver_ergotropy_in_cells":round(float(work),10),
                        "Bell_after_two_outcome_phase_feedback":round(float(fidelity),10)}
    original = [OLD["active"]["heat"][v] for v in ("3","0","-3")]
    for name in ("no_processing","match_old_heat"):
        assert np.allclose(data[name]["balanced_source_heat"],original)
        assert np.isclose(data[name]["active_heat_receiver_ergotropy_in_cells"],
                          OLD["maximum_active_cyclic_mean_work"])
    assert np.allclose([data[k]["Bell_after_two_outcome_phase_feedback"] for k in data],[.75,1,1])
    for h in range(H.TOP+1):
        for n in range(11,H.THERM["work_top"]+1):
            for receiver in (0,H.TOP-14):
                histories(h, (0,n,receiver))
    for theta in np.linspace(0,pi/2,13):
        for sign in (-1,1):
            unitary = analysis_matrix(theta,sign==1,"match_old_heat")
            vectors = (N, cos(theta)*N-1j*sin(theta)*J)
            assert all(np.isclose(abs((unitary @ v)[1])**2, sin(theta)**2/2) for v in vectors)
        for r in (0.,.5,1.):
            marked_optimization(theta,r*np.exp(.42j))
    theta = H.ANGLE
    limits = [(1-cos(theta))/2,(1+cos(theta))/2]
    offsets = CLOCK["testable_coupled_proxy"]["post_source_rate_offsets_plus_zero_minus"]
    p = float(H.RATIO**3/(1+H.RATIO**3))
    markers = [np.exp(1j*v/2)*cos(v/2) for v in (offsets[0],offsets[2])]
    f = [marked_optimization(theta,gamma) for gamma in markers]
    jump_target = sin(theta)**2/2
    joint = [preserve_heat_after_marker(theta,gamma,jump_target) for gamma in markers]
    assert preserve_heat_after_marker(theta,0.,jump_target) is None
    low_overlap = cos(theta)/sqrt(1+cos(theta)**2)
    assert preserve_heat_after_marker(theta,low_overlap,jump_target) is not None
    assert preserve_heat_after_marker(theta,low_overlap-1e-6,jump_target) is None
    conditional = np.array(data["no_processing"]["heat_plus_zero_minus_for_roots0_1"])
    calibration_gap = np.sum(abs(conditional[0]-conditional[1]))/2
    charge = np.array([3.,0.,-3.])
    new_table = np.array(data["match_old_heat"]["heat_plus_zero_minus_for_roots0_1"])
    extra_receiver_energy = (new_table-conditional) @ charge
    assert np.allclose(extra_receiver_energy,[-9/8,9/8])
    fresh_counts = []
    for marker in markers:
        copies = 1
        while abs(marker)**copies >= low_overlap:
            copies += 1
        assert preserve_heat_after_marker(theta,abs(marker)**(copies-1),jump_target) is not None
        assert preserve_heat_after_marker(theta,abs(marker)**copies,jump_target) is None
        fresh_counts.append(copies)
    same_clock = [round(abs(cos(n*offsets[0]/2)),9) for n in (3,6)]
    assert same_clock[0] < low_overlap < same_clock[1]
    return {"endpoint_analyses":data,"common_jump_interval_per_active_bin":np.round(limits,10).tolist(),
            "minimal_unread_marker_overlap_for_old_balanced_heat_at_each_bin":round(low_overlap,10),
            "minimum_worst_change_in_old_root_conditional_heat_law_for_exact_recovery":round(calibration_gap/2,9),
            "analysis_step_mean_energy_to_thermal_receiver_for_known_roots":np.round(extra_receiver_energy,8).tolist(),
            "unread_2232_one_second_equatorial_clock_optimal_Bell_given_shell":
                round(float((1-p)*f[0]+p*f[1]),10),
            "with_same_clock_and_original_heat_rates_given_each_bin_optimal_Bell":
                round(float((1-p)*joint[0]+p*joint[1]),10),
            "first_fresh_clock_count_precluding_common_old_heat_plus_and_minus":fresh_counts,
            "same_uncopied_clock_positive_heat_overlap_at_three_and_six_windows":same_clock,
            "sealed_orthogonal_earlier_heat_record_best_Bell":round(marked_optimization(theta,0.),10),
            "all_energy_shells_and_no_loan_source":OLD["source_fraction_also_challenging_active_heat_levels"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    values = run()
    if args.check:
        assert values == json.loads((HERE / "results.json").read_bytes())
        print("2234 verified physical equal-energy readouts, matched actual heat statistics and conditional reference recovery.")
    else:
        print(json.dumps(values,indent=2))
