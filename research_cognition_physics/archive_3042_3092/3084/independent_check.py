"""Third-clock readout through a causal acoustic relay, independently of the main solver."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def density(ket):
    return np.outer(ket, ket.conj())


def distance(left, right):
    return float(np.abs(np.linalg.eigvalsh(left-right)).sum()/2)


def acoustic_channel(rho, survival, coherence):
    result = np.zeros((2,2), dtype=complex)
    result[1,1] = survival*rho[1,1]
    result[0,0] = rho[0,0]+(1-survival)*rho[1,1]
    result[0,1] = coherence*rho[0,1]
    result[1,0] = coherence.conjugate()*rho[1,0]
    return result


def run():
    arrival = 9*math.pi/2
    blocks = []
    for d in (4/9, 2*math.sqrt(340)/9):
        end = []
        others = []
        angles = []
        for squared in (2+26/27, 2-26/27):
            h = np.array([[0,math.sqrt(squared)],[math.sqrt(squared),2*d]])
            values, basis = np.linalg.eigh(h)
            propagator = (basis*np.exp(-1j*arrival*values))@basis.T
            end.append(propagator[0,0])
            others.append(abs(propagator[1,0])**2)
            angles.append(round(math.sqrt(squared+d*d)*arrival/math.pi))
        assert max(others)<1e-24
        blocks.append((-(end[0]-end[1])/2, angles))
    phase = blocks[1][0]/blocks[0][0]
    plus = np.ones(2)/math.sqrt(2)
    charged = plus*np.array([1,phase])
    source, tag = density(plus), density(charged)
    local = distance(source,tag)
    overlap = float(abs(np.vdot(plus,charged)))
    assert np.isclose(local**2+overlap**2,1)
    survival = .68
    observed_f, width = .820, .003
    real_kappa = (4*observed_f-1-survival)/2
    smallest = real_kappa-2*width
    largest = math.sqrt(survival)
    # Measured excited-state population and normalized Choi identity overlap,
    # with an assumed dark, pure ground output.
    for kappa in (real_kappa, complex(real_kappa, math.sqrt(survival-real_kappa**2))):
        choi = np.zeros((4,4),complex)
        for i in range(2):
            for j in range(2):
                basis = np.zeros((2,2)); basis[i,j]=1
                choi += np.kron(basis,acoustic_channel(basis,survival,kappa))/2
        bell = np.array([1,0,0,1])/math.sqrt(2)
        assert min(np.linalg.eigvalsh(choi))>-1e-14
        assert np.isclose(np.vdot(bell,choi@bell),observed_f)
        assert np.isclose(distance(acoustic_channel(source,survival,kappa),
                                   acoustic_channel(tag,survival,kappa)),abs(kappa)*local)
    # Helstrom measurement and subsequent conservative occupation signaling.
    _, ev = np.linalg.eigh(source-tag)
    pos = ev[:,-1]
    probs = [float(np.vdot(pos, state@pos).real) for state in (source,tag)]
    classical_dist = abs(probs[0]-probs[1])*survival
    remote = [local*real_kappa,local*largest]
    # J/h = 2.5 kHz is the admitted scale example in round 3083.
    j_hz = 2500
    clock_hz, acoustic_hz = .37*j_hz, 3.976e9
    pump_quantum = (acoustic_hz-clock_hz)*6.62607015e-34
    # Flat source amplitudes on 1..N support one exact lowering path to 0..N-1.
    ladder = []
    for number in (6,7,12,13):
        a = np.r_[0.,np.ones(number)]/math.sqrt(number)
        b = np.r_[np.ones(number),0.]/math.sqrt(number)
        overlap_pump = float(a@b)
        ladder.append(dict(number=number, converter_overlap=overlap_pump,
                           pump_mean_energy_J=(number+1)*pump_quantum/2,
                           one_converter_far_binary_success=(1+real_kappa*local*overlap_pump)/2,
                           two_converter_far_binary_success=(1+real_kappa*local*overlap_pump**2)/2))
    single_trip_s, completion_s = 500e-9,700e-9
    source_t = arrival/(2*math.pi*j_hz)
    return dict(return_integer_pairs=[a for _,a in blocks],
                sector_clock_phase_rad=float(np.angle(phase)), near_clock_trace_distance=local,
                relative_sector_coherence=overlap,
                reused_acoustic_calibration=dict(transfer_population=survival,
                    process_identity_fidelity=observed_f, reported_width=width,
                    coherence_real=real_kappa, cp_magnitude_max=largest,
                    near_to_far_min_magnitude_one_width=smallest),
                optimal_binary_success_near=(1+local)/2,
                direct_clock_far_trace_distance=remote,
                direct_clock_far_binary_success=[(1+d)/2 for d in remote],
                direct_clock_far_binary_lower_one_width=(1+smallest*local)/2,
                read_then_classical_occupation_far_trace_distance=classical_dist,
                read_then_classical_occupation_far_binary_success=(1+classical_dist)/2,
                three_equiprobable_label_guess_direct=[(1+d)/3 for d in remote],
                within_signed_code_far_label_guess=.5,
                conversion=dict(clock_Hz=clock_hz, acoustic_carrier_Hz=acoustic_hz,
                                pump_quantum_J=pump_quantum, ladders=ladder,
                                guaranteed_coherent_advantage_threshold=survival/real_kappa),
                complete_local_cycle_s=source_t,
                acoustic_single_trip_s=single_trip_s,
                full_transfer_duration_s=completion_s,
                earliest_nominal_acoustic_arrival_of_final_record_s=source_t+single_trip_s,
                final_record_plus_plateau_s=source_t+completion_s,
                acoustic_velocity_m_per_s=.002/single_trip_s,
                minimum_J_over_h_for_local_cycle_shorter_than_transit_Hz=9/(4*single_trip_s),
                observed_independent_acoustic_phase_over_pi=dict(
                    returning_phonon_probe=.40, independent_model=.41,
                    remote_Ramsey_probe=.95, independent_Ramsey_model=.99))


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    output=HERE/"independent_results.json"
    if args.check:
        assert close(result,json.loads(output.read_text(encoding="utf-8")))
        print("3084 local phase, directional acoustic alternatives, source degeneracy and timing verified")
    elif args.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(result,indent=2))
