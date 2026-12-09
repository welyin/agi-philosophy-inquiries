"""From signed mechanical response to a two-emitter polarization witness."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
SPINS = np.array(list(itertools.product((1, -1), repeat=2)))
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def filters(w, frequency, stop):
    # Integrals F = ∫f exp(iwt), B = ∫f(t) sin(w(t-s)) f(s) over ordered times.
    def complex_int(x):
        return stop*np.exp(.5j*x*stop)*np.sinc(x*stop/(2*np.pi))
    def cosine_int(x):
        return stop*np.sinc(x*stop/np.pi)
    f = (complex_int(w+frequency)-complex_int(w-frequency))/(2j)
    b = (w*(stop-cosine_int(2*frequency))/2
         - frequency*(cosine_int(frequency-w)-cosine_int(frequency+w))/2)/(w**2-frequency**2)
    return f, b


def independently_integrate_filter(w, nu, stop):
    # Integrate the causal oscillator equation with a sinusoidal source by quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(160)
    t = (nodes+1)*stop/2
    f = np.sin(nu*t)
    displacement = ((w[:, None]*f - nu*np.sin(w[:, None]*t)) /
                    (w[:, None]**2-nu**2))
    return displacement @ (weights*f*stop/2)


def impulse_records(positions, count, times):
    incidence = np.roll(np.eye(count), 1, axis=1)-np.eye(count)
    eigenvalues, vectors = np.linalg.eigh(incidence.T @ incidence)
    w = np.sqrt(eigenvalues[1:])
    projection = incidence @ vectors[:, 1:]
    signal = np.sin(times[:, None]*w)/w
    return np.array([signal @ (projection[0]*projection[p]) for p in positions]).T


def prediction(weights, cross, w, beta, drive, nu, stop, weight_bound):
    f, b = filters(w, nu, stop)
    np.testing.assert_allclose(b, independently_integrate_filter(w, nu, stop), atol=3e-10)
    phase_filter = drive**2*b/w
    noise_filter = drive**2*abs(f)**2/(4*w*np.tanh(beta*w/2))
    phase = float(phase_filter @ cross)
    covariance = np.array([[noise_filter @ weights, noise_filter @ cross],
                           [noise_filter @ cross, noise_filter @ weights]])
    rho = np.empty((4, 4), complex)
    matrix_entry_bounds = np.zeros((4, 4))
    for i, left in enumerate(SPINS):
        for j, right in enumerate(SPINS):
            delta = left-right
            sign = np.prod(left)-np.prod(right)
            rho[i, j] = np.exp(-delta @ covariance @ delta + 1j*sign*phase)/4
            # For two physical positive spectral matrices, exp(-x) is 1-Lipschitz at x>=0.
            noise_error = (np.abs(delta).sum()**2)*np.sum(noise_filter*weight_bound)
            phase_error = abs(sign)*np.sum(abs(phase_filter)*weight_bound)
            matrix_entry_bounds[i,j] = min(2, noise_error+phase_error)/4
    np.testing.assert_allclose(np.trace(rho), 1)
    assert np.linalg.eigvalsh(rho).min() >= -1e-13
    def corr(a, b):
        return float(np.trace(rho @ np.kron(a,b)).real)
    xx, yz, zy = corr(X,X),corr(Y,Z),corr(Z,Y)
    fidelities = [(1+xx-sign*(yz+zy))/4 for sign in (-1,1)]
    for sign, fid in zip((-1,1), fidelities):
        target = np.exp(1j*sign*np.pi/4*np.prod(SPINS, axis=1))/2
        np.testing.assert_allclose(target.conj() @ rho @ target, fid, atol=1e-13)
    equal_sign_work = drive**2*np.sum((weights+cross)*abs(f)**2)
    opposite_sign_work = drive**2*np.sum((weights-cross)*abs(f)**2)
    return {"signed_ZZ_phase": phase, "local_flip_exponent": 4*covariance[0,0],
            "mechanical_work_same_opposite_branches": [equal_sign_work, opposite_sign_work],
            "correlators_XX_YZ_ZY": [xx,yz,zy], "fidelity_minus_plus": fidelities,
            "witness_error_from_sample_errors_only": np.sum(matrix_entry_bounds)/4}


def compute(p):
    old = json.loads((BASE/p["from_emitter"]).read_text(encoding="utf8"))
    slope = (old["gaps_at_plus_and_minus_Q"][0][0]-old["gaps_at_plus_and_minus_Q"][0][1])/(2*old["static_Q"])
    beta = np.log1p(1/old["thermal_mean_n"])
    drive = p["fraction_of_gap_slope"]*slope
    n = p["sites"]
    assert n % 2 == 0 and p["mass"] == p["spring"] == 1
    positions = [0]+p["receiver_bonds"]
    times = p["impulse_time_step"]*np.arange(p["impulse_samples"])
    response = impulse_records(positions,n,times)
    momenta = 2*np.pi*np.arange(1,n//2+1)/n
    w = 2*np.sin(momenta/2)
    design = np.sin(times[:,None]*w)/w
    inverse = np.linalg.pinv(design)
    weights = inverse @ response
    np.testing.assert_allclose(design @ weights, response, atol=2e-13)
    error = np.sum(abs(inverse), axis=1)*p["postulated_max_error_per_impulse_sample"]
    multiplicity = np.full(len(w),2)
    multiplicity[-1] = 1
    for i, d in enumerate(positions):
        np.testing.assert_allclose(weights[:,i], multiplicity*w**2*np.cos(momenta*d)/n, atol=5e-13)
    target_w = w[p["carrier_mode"]-1]
    cycles = p["carrier_cycles"]
    nu = (1-1/cycles)*target_w
    ends = {"first_zero": np.pi/nu, "mid": cycles*np.pi/target_w,
            "full": 2*np.pi*cycles/target_w}
    out = {"impulse_sampling_interval": p["impulse_time_step"],
           "resolved_positive_angular_frequencies": w.tolist(),
           "response_weight_sums": dict(zip(map(str, positions),weights.sum(axis=0).tolist())),
           "measured_cross_weights_on_selected_line": dict(zip(map(str,positions),weights[p["carrier_mode"]-1].tolist())),
           "max_weight_error": float(error.max()), "response_fit_condition_number":float(np.linalg.cond(design)),
           "beta":beta, "local_drive":drive, "drive_frequency":nu, "read_times":ends}
    for column, d in enumerate(positions[1:],start=1):
        out[f"bond_separation_{d}"] = {name:prediction(weights[:,0],weights[:,column],w,beta,drive,nu,t,error)
                                       for name,t in ends.items()}
    return out


def equal(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            equal(actual[key], saved[key])
    else:
        np.testing.assert_allclose(actual,saved,atol=3e-12,rtol=1e-11)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args=cli.parse_args()
    data=compute(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    save=BASE/"results.json"
    if args.check:
        equal(data,json.loads(save.read_text(encoding="utf8")))
        print("3263 main OK")
    else:
        save.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
