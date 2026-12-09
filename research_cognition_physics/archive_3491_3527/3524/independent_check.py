"""Nearly uniform strain: a small direction-resolving force on a finite-voltage ring."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def op_function(op, f):
    e, v = np.linalg.eigh(op)
    return (v * f(e)) @ v.conj().T


def average(op, rho, e, t, width):
    """Eigenbasis of H, with one random uniformly timed single-shot read."""
    d = e[:, None] - e
    phases = np.exp(1j * d * (t + width/2)) * np.sinc(d * width/(2*np.pi))
    return float(np.trace((op * phases) @ rho).real)


def evaluate(p):
    results = []
    for epsilon in p["extra_first_edge_slope"]:
        arms = {j: [[] for _ in p["delays_after_switch_off"]] for j in (0, 1)}
        mus, bandsums, energies, ratios = [], [], [], []
        for spin in (1, -1):
            a = p["onsite"] * np.eye(4, dtype=complex)
            au, ab = np.zeros_like(a), np.zeros_like(a)
            for j in range(4):
                k = (j+1) % 4
                h = -p["hop"] * np.exp(1j * spin * p["intrinsic_loop_phase"]/4)
                slope = p["base_edge_strain_slope"] + (epsilon if j == 0 else 0)
                for op, value in ((a, h), (au, slope*h), (ab, 1j*h/4)):
                    op[k,j], op[j,k] = value, value.conjugate()
            z, v = np.linalg.eigh(a)
            e = np.log(z)
            dz = z[:,None] - z
            de = e[:,None] - e
            log_deriv = np.empty_like(dz)
            np.divide(de, dz, out=log_deriv, where=abs(dz)>1e-12)
            np.fill_diagonal(log_deriv, 1/z)
            h0 = (v*e) @ v.conj().T
            hu = (v.conj().T@au@v) * log_deriv
            force = -hu
            n = v[:,0]
            mu = float(-(n.conj() @ ab @ n).real/z[0])
            mus.append(mu)
            source = np.diag([0.,p["maximum_contact_voltage_span"],0.,0.])
            qrn = v.conj().T @ source @ n
            band_weight = np.ones(4)
            band_weight[1:] = np.expm1(e[1:]-e[0])/(e[1:]-e[0])
            total = float(band_weight @ np.imag(qrn.conj()*hu[:,0])/4)
            bandsums.append(total)
            ratios.append(total/mu)
            assert abs(total - mu*epsilon*p["maximum_contact_voltage_span"]/8)<1e-12
            for j in (0,1):
                gate = np.zeros((4,4))
                gate[j,j] = p["onsite_pulse_voltage"]
                pulse = op_function(h0+gate,lambda x:np.exp(-1j*p["onsite_pulse_duration"]*x))
                psi = v.conj().T @ pulse @ n
                density = np.outer(psi,psi.conj())
                work = float(np.dot(np.diag(density).real,e)-e[0])
                energies.append(work)
                for i,t in enumerate(p["delays_after_switch_off"]):
                    avg = average(force,density,e,t,p["sampling_window_width"])
                    second = average(force@force,density,e,t,p["sampling_window_width"])
                    arms[j][i].append([avg,second])
        assert np.ptp(energies)<1e-12 and abs(mus[0]+mus[1])<1e-12
        mixture = np.array([p["up_spin_population"],1-p["up_spin_population"]])
        windows=[]
        for i,t in enumerate(p["delays_after_switch_off"]):
            left, right = (np.array(arms[j][i]) for j in (0,1))
            dspin = right[:,0]-left[:,0]
            assert abs(sum(dspin))<1e-12
            mean0, second0 = mixture @ left
            mean1, second1 = mixture @ right
            diff = mean1-mean0
            varsum = second0+second1-mean0**2-mean1**2
            failures = p["sign_failure_probability"]
            n = math.ceil(varsum/(failures*diff**2))
            windows.append(dict(delay=t, difference_by_spin=dspin.tolist(), mean_site0=mean0,
                                mean_site1=mean1, mixture_force_difference=diff,
                                variance_sum=varsum, sufficient_repeats_per_site_for_sign=n,
                                cyclic_electric_work_for_repetitions=2*n*energies[0]))
        prediction = (windows[0]["mixture_force_difference"] *
                      windows[1]["difference_by_spin"][0]/windows[0]["difference_by_spin"][0])
        assert abs(prediction-windows[1]["mixture_force_difference"])<1e-12
        results.append(dict(extra_slope=epsilon, calibrated_voltage_span=8/epsilon,
                            ground_moment_by_spin=mus, raw_mixed_read_by_spin=bandsums,
                            unknown_partner_moment=float(mixture@mus), raw_unknown_partner=float(mixture@bandsums),
                            raw_fraction=ratios[0], bounded_weak_moment_error=p[
                                "assumed_absolute_error_of_normalized_mixed_spectrum"]/ratios[0],
                            work_per_pulse=energies[0], windows=windows,
                            predicted_second_window=prediction,
                            translation_invariant_preparation_difference_bound=2*epsilon*p["hop"]/z[0]))
    return results


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-11)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    config=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    data=evaluate(config)
    path=HERE/"independent_results.json"
    if options.check:
        assert same(data,json.loads(path.read_text(encoding="utf-8")))
        print("3524 bounded-voltage witness, pulse work, and noise limits verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
