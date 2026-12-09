"""Calibrate an oscillator with static electric and magnetic energy storage, then release its source."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/"inputs.json").read_bytes())


def calibration():
    positions = np.asarray(SPEC["clamp_positions"])
    slopes = [np.log(v[1]/v[0])/(positions[1]-positions[0])
              for v in (SPEC["electric_energy_ratios"], SPEC["magnetic_energy_ratios"])]
    return (slopes[0]+slopes[1])/2, (slopes[1]-slopes[0])/2


def profile(x):
    return x**3*(x*x-1)/(1+x*x)**2.5


def config_matrices(n_pump, max_photons, rate, impedance, distortion, integration_order):
    # Project the chosen coefficient function in the infinite oscillator basis.
    # Gaussian quadrature integrates matrix elements in the pump vacuum length units.
    nodes, weights = np.polynomial.hermite_e.hermegauss(integration_order)
    weights = weights / np.sqrt(2*np.pi)
    polys = np.polynomial.hermite_e.hermevander(nodes, n_pump-1)
    polys /= np.sqrt([float(math.factorial(i)) for i in range(n_pump)])
    def project(values):
        return polys.T @ ((weights*values)[:,None]*polys)
    log_b = impedance*nodes+distortion*profile(nodes)
    electric = project(np.exp(rate*nodes-log_b))
    magnetic = project(np.exp(rate*nodes+log_b))
    photons = np.arange(0, max_photons+1, 2)
    diag = np.diag(photons+0.5)
    pair = np.diag(np.sqrt((photons[1:]-1)*photons[1:])/2,1)
    pair = pair+pair.T
    field = 0.5*(np.kron(electric,diag-pair)+np.kron(magnetic,diag+pair))
    pump_energy = np.repeat(SPEC["pump_frequency"]*(np.arange(n_pump)+0.5),len(photons))
    photon_energy = np.tile(photons+0.5,n_pump)
    matrix = field + np.diag(pump_energy)
    return matrix,pump_energy,photon_energy,photons


def release(n_pump,max_photons,rate,impedance,distortion,time,order):
    h, pump, light, photons = config_matrices(n_pump,max_photons,rate,impedance,distortion,order)
    values, modes = np.linalg.eigh(h)
    n_signal = len(photons)
    input_cols = [0,n_signal]
    final = modes @ (np.exp(-1j*values*time)[:,None]*modes[input_cols,:].T)
    final0, final1 = [x.reshape(n_pump,n_signal) for x in final.T]
    probs = abs(final[:,1])**2
    gain_light = probs @ light-light[n_signal]
    gain_pump = probs @ pump-pump[n_signal]
    interaction = h-np.diag(pump+light)
    gain_interaction = (np.vdot(final[:,1],interaction@final[:,1]).real
                        -interaction[n_signal,n_signal])
    assert abs(gain_light+gain_pump+gain_interaction)<1e-10
    # Map a pump qubit entangled with a spectator to the cavity's vacuum/two-photon code.
    # The receiver compares with the predetermined free-evolution and resonant -i phase.
    relative = -1j*np.exp(-1j*SPEC["pump_frequency"]*time)
    bell = sum(abs(final0[:,0]+relative.conjugate()*final1[:,1])**2)/4
    return {"single_quantum_to_pair_and_source_vacuum":abs(final1[0,1])**2,
            "pair_probability_all_source_states":sum(abs(final1[:,1])**2),
            "bell_fidelity_tracing_source":bell,
            "energy_changes_light_pump_interaction":[gain_light,gain_pump,gain_interaction],
            "bare_to_pair_matrix_element":h[1,n_signal]}


def calculate():
    rate,beta = calibration()
    g = beta/np.sqrt(2)
    time = np.pi/(2*abs(g))
    runs={}
    for name,imp,dist in (("common_rate_only",0,0),("calibrated_model",beta,0),
                          ("curved_impedance",beta,SPEC["alternative_distortion"])):
        fine=release(12,14,rate,imp,dist,time,180)
        finer=release(14,18,rate,imp,dist,time,224)
        for key in fine:
            np.testing.assert_allclose(fine[key],finer[key],rtol=8e-6,atol=3e-7)
        x,w = np.polynomial.hermite_e.hermegauss(240)
        log_b = imp*x+dist*profile(x)
        moment = (w @ (x*np.exp(rate*x)*np.sinh(log_b)))/(2*np.sqrt(np.pi))
        np.testing.assert_allclose(moment,finer["bare_to_pair_matrix_element"],atol=3e-10)
        finer["pair_matrix_element_from_static_moment"] = moment
        finer["charge_energy_over_clock_ratio_at_two"] = np.exp(-2*imp-dist*profile(2.0))
        runs[name]=finer
    np.testing.assert_allclose(runs["common_rate_only"]["pair_probability_all_source_states"],0,atol=1e-18)
    return {"frequency_slope":rate,"impedance_factor_slope":beta,"leading_pair_coupling":g,
            "ideal_conversion_time":time,"runs":runs}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k])
    else:np.testing.assert_allclose(a,b,rtol=5e-7,atol=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=calculate()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        verify(result,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3254: static calibration, quantized source, energy balance and spectator checked")
