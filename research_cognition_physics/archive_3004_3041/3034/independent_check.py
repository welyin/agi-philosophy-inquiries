"""Switch unchanged material between one 12-site bus and two 6-site buses."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


N, M, A, WIDTH = 6, 1., .5, .2
SPRING = 1/A**2
AREATOL, CLOCKTOL = .0002, .0001
FLAGS = tuple(itertools.product((0,1), repeat=2))


def spring_matrix(b,c):
    k = np.eye(2*N)*M**2
    for rail in (0,1):
        for j in range(N):
            switch = b if j==N-1 else c if j==N//2-1 else 0
            d = np.zeros(2*N)
            d[rail*N+j] = 1
            d[(rail^switch)*N+(j+1)%N] = -1
            k += SPRING*np.outer(d,d)
    return k


def calibrated_pulses():
    eig = np.sqrt(np.linalg.eigvalsh(spring_matrix(1,0)))
    unique = [x for j,x in enumerate(eig) if j==0 or x-eig[j-1]>1e-7]
    # Real nullspace of the simultaneous displacement conditions.
    phases = np.exp(2j*np.outer(unique,np.arange(15)))
    real = np.vstack([phases.real,phases.imag])
    singular = np.linalg.svd(real,full_matrices=True)
    assert singular[1][-1] > 1.e-4
    train = singular[2][-1]
    train *= np.sign(train[0])/max(abs(train))
    return train


def track(omega, vertices, train, bsign):
    # Classical forced trajectories, initially at the origin, in real normal modes.
    # The field-independent quantum phase is half the integral of force times position.
    q = np.zeros_like(omega)
    p = np.zeros_like(omega)
    phase = 0.
    peak = 0.
    events = [(2*j,0,train[j]) for j in range(15)]
    events += [(2*j+1,1,bsign*train[j]) for j in range(15)]
    last = 0.
    for start,idx,area in sorted(events):
        t = start-last
        co,si = np.cos(omega*t),np.sin(omega*t)
        q,p = co*q+si*p/omega, co*p-omega*si*q
        f = area*vertices[idx]/WIDTH
        co,si = np.cos(omega*WIDTH),np.sin(omega*WIDTH)
        q0 = f/omega**2
        int_q = q0*WIDTH+(q-q0)*si/omega+p*(1-co)/omega**2
        phase += np.dot(f,int_q)/2
        q,p = q0+co*(q-q0)+si*p/omega, co*p-omega*si*(q-q0)
        peak = max(peak,float(np.dot(p,p)/2+np.dot(omega*q,omega*q)/2))
        last = start+WIDTH
    residual = np.linalg.norm(np.sqrt(omega/2)*q+1j*p/np.sqrt(2*omega))
    return float(phase),float(residual),peak


def compare(topology,train,site_a,site_b):
    eig,u = np.linalg.eigh(spring_matrix(*topology))
    omega = np.sqrt(eig)
    pm = [track(omega, u[[site_a,site_b]],train,z) for z in (1,-1)]
    phi = (pm[0][0]-pm[1][0])/2
    assert max(x[1] for x in pm) < 1.e-12
    return {"cross_phase":phi,"return_amplitude_residual_upper_numeric": max(x[1] for x in pm),
            "largest_end_of_pulse_field_energy":max(x[2] for x in pm)}


def run():
    train = calibrated_pulses()
    records = {str(b)+str(c):compare((b,c),train,1,N+1) for b,c in FLAGS}
    phis = [records[str(b)+str(c)]["cross_phase"] for b,c in FLAGS]
    contrast = (phis[1]+phis[2]-phis[0]-phis[3])/2
    ref = compare((1,0),train,0,1)["cross_phase"]
    gain_bounds = np.array([.605,.617])/ref
    upper_gain = gain_bounds[-1]
    wt = np.sum(np.abs(train))
    wmax = math.sqrt(1+4/A**2)
    alpha_a = (15*AREATOL+wt*wmax*CLOCKTOL)/math.sqrt(2*M)
    alpha_b = (15*AREATOL+upper_gain*wt*wmax*CLOCKTOL)/math.sqrt(2*M)
    commuting_end_error = alpha_a*alpha_b
    # Only the connected configurations have a cross influence, even with pulse jitter.
    single_phase_error = ((15*AREATOL)*wt*(1+upper_gain)+(15*AREATOL)**2)/(2*M)
    single_phase_error += upper_gain*wt**2*CLOCKTOL
    # In one entry, repeated q,p sign reversals use identical actual source histories
    # up to the signed couplings. Then the common characteristic function cancels.
    min_visibility = 1-2*alpha_a*(2+math.sqrt(5))
    n_shots = 10_000_000
    measured_quad_halfwidth = .01
    delta_complex = np.sqrt(2.)*measured_quad_halfwidth
    per_argument_error = math.asin(delta_complex/min_visibility)
    angle_center = -16*contrast
    angle_range = sorted([g*angle_center for g in gain_bounds])
    angle_error = 16*(single_phase_error+commuting_end_error)+16*per_argument_error
    measured_box = [angle_range[0]-angle_error,angle_range[1]+angle_error]
    assert 0 < measured_box[0] and measured_box[1] < np.pi
    assert abs(contrast-phis[1])<1.e-12 and abs(phis[0])+abs(phis[3])<1.e-12
    # Readout calibrated offset <=.004; remaining .006 assigned to sampling.
    # Independent dichotomic shots with either eigenvalue +/-1, 32 quadratures.
    sample_fail = 64*math.exp(-n_shots*.006**2/2)
    null_box_halfwidth = 16*per_argument_error
    signed_null_gap = measured_box[0]-null_box_halfwidth
    assert signed_null_gap > 0
    return {"unit_train":train.tolist(),"configurations":records,
            "adjacent_gain_reference":ref,"gain_interval":gain_bounds.tolist(),
            "two_switch_contrast":contrast,"nominal_phase_loop_angle":angle_center,
            "displacement_bounds":[alpha_a,alpha_b],"visibility_lower_E4":min_visibility,
            "per_connected_phase_error":single_phase_error,"weyl_commutation_angle_bound":commuting_end_error,
            "circular_phase_tomography_halfwidth":per_argument_error,
            "predicted_four_config_phase_box":measured_box,"no_field_cross_phase_halfwidth":null_box_halfwidth,
            "minimum_measured_box_gap":signed_null_gap,
            "shots_per_axis":n_shots,"all_32_mean_failure_upper":format(sample_fail,".4e")}


def compare_saved(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare_saved(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-10,atol=2.e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args = parser.parse_args()
    value = run()
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    else:
        compare_saved(value,json.loads(path.read_text(encoding="utf-8")))
        print("3034 switch, finite spin echo, closure and readout check OK")
