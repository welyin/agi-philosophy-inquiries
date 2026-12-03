"""Direct interferometer branches on the 2199 material, with signed partner readout."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def import_service(path):
    spec = importlib.util.spec_from_file_location("original2199", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def interferometer(d, exchange, source):
    drive = np.diag(np.exp(0.5j*d))
    plus = drive @ exchange @ drive.conj().T
    minus = drive.conj().T @ exchange @ drive
    return np.trace(plus @ source @ minus.conj().T)


def fourier(chi, a, b, alpha, weight, coherence):
    diagonal = (a+b)/2 + (a*np.exp(-1j*chi) + b*np.exp(1j*chi))/2
    return weight*diagonal + 2j*alpha*coherence*np.sin(chi/2)


def pointer_checks(service, accepted, z, x, v, lam):
    # Keep both reference bits throughout all four visits.
    front = np.kron(service.control(x, 1) @ service.control(z, 0), np.eye(4))
    bells = np.eye(4).reshape(-1)/2
    incoming = np.kron(accepted/lam, np.outer(bells, bells))
    midpoint = front @ incoming @ front.conj().T
    flip_mid = np.kron(z, np.eye(16))
    identity = np.eye(midpoint.shape[0])
    error_rate = (1-v)/2
    arms = (np.sqrt(1-error_rate)*identity, np.sqrt(error_rate)*flip_mid)
    page = [[front @ (left @ midpoint @ right.conj().T) @ front.conj().T
             for right in arms] for left in arms]
    correction = np.kron(z, np.kron(np.kron(np.eye(2), service.Z), np.eye(4)))
    recovered = page[0][0] + correction @ page[1][1] @ correction
    ideal = front @ midpoint @ front.conj().T
    np.testing.assert_allclose(recovered, ideal, atol=1e-13)
    public_x = np.trace(correction @ (page[0][1]+page[1][0])).real
    assert np.isclose(public_x, np.sqrt(1-v*v))
    # The two local corrections commute with each component of the free Hamiltonian.
    assert np.allclose(z, np.diag(np.diag(z)))
    bus_flip = np.kron(z, np.eye(16))
    client_flip = np.kron(np.eye(12), np.kron(np.kron(np.eye(2), service.Z), np.eye(4)))
    mixed_bus = (1-error_rate)*ideal + error_rate*bus_flip @ ideal @ bus_flip
    independent = (1-error_rate)*mixed_bus + error_rate*client_flip @ mixed_bus @ client_flip
    outcome = np.kron(np.kron(service.Z, service.X), np.kron(np.eye(2), service.X))
    reductions = {}
    for name, data in (("common",page[0][0]+page[1][1]),
                       ("independent",independent),("corrected_common",recovered)):
        grouped = lam*data.reshape(12,16,12,16)
        reductions[name] = (np.trace(grouped,axis1=1,axis2=3),
                            np.einsum("aibj,ji->ab",grouped,outcome))
    return {"active_flag_rate": lam, "public_correction_bit_one_active": error_rate,
            "public_correction_bit_one_per_source": lam*error_rate,
            "coherent_page_and_occupations_per_source": lam*public_x,
            "copied_kick_bit_and_conjugate_page_per_source": 0,
            "good_branch_restoration_fidelity_after_page_correction": 1}, reductions


def compute(cfg):
    service = import_service(HERE/cfg["service"])
    original = json.loads((HERE/cfg["service_config"]).read_bytes())
    rotation, source, populations, alpha = service.load_source(original)
    n_a = np.repeat([0,0,1,1], 3)
    n_b = np.repeat([0,1,0,1], 3)
    n_w = np.tile(np.arange(3), 4)
    active = np.diag(np.isin(np.arange(12), [4,5,6,7]))
    inactive = np.eye(12)-active
    good = active @ source @ active
    quiet = inactive @ source @ inactive
    z = np.diag(1-2*n_a)
    swap = rotation(np.pi/4)
    x = swap @ z @ swap.T
    a, b = populations[1:3]
    lam = a+b
    v = cfg["pointer_visibility"]
    freq = json.loads((HERE/cfg["energy_calibration"]).read_bytes())["approximate_larmor_Hz"]
    h = json.loads((HERE/cfg["spectrometer_preparation"]).read_bytes())["Planck_J_s"]
    for conserved in (n_a+n_b, n_w-n_b):
        assert np.allclose(swap @ np.diag(conserved), np.diag(conserved) @ swap)
    page, full = pointer_checks(service,good,z,x,v,lam)
    out = {}
    for model, corr in (("common",1.),("independent",v*v),("corrected_common",1.)):
        marginal = 1. if model == "corrected_common" else v
        rho = quiet.copy()
        signed = np.zeros_like(source)
        probabilities = {}
        for s in (1,-1):
            for t in (1,-1):
                probability = (1+s*marginal+t*marginal+s*t*corr)/4
                assert probability >= -1e-15
                probabilities[f"{s},{t}"] = probability
                block = good if s==1 else z @ good @ z
                rho += probability*block
                signed += t*probability*block
        # Independent check from the full midpoint pointer, four visits and two partners.
        raw_bus, signed_bus = full[model]
        np.testing.assert_allclose(raw_bus+quiet, rho, atol=1e-13)
        np.testing.assert_allclose(signed_bus, signed, atol=1e-13)
        # All public pointer arms use the same accepted filter; rejected K score is zero.
        for pa,pb,pw in cfg["phase_triples_rad"]:
            phase = -pa+pb+pw
            d = pa*n_a+pb*n_b+pw*n_w
            assert np.isclose(interferometer(d, swap, rho),
                              1-lam+fourier(phase,a,b,alpha,1.,marginal))
            assert np.isclose(interferometer(d, swap, signed),
                              fourier(phase,a,b,alpha,marginal,corr))
        current = swap.T @ np.diag(n_b) @ swap - np.diag(n_b)
        mean = np.trace(current @ rho).real
        signed_mean = np.trace(current @ signed).real
        joint = interferometer(np.pi*n_b,swap,signed).imag
        unsigned = interferometer(np.pi*n_b,swap,rho).imag
        k = np.trace(signed).real
        moments = [unsigned/(2*alpha), k/lam, joint/(2*alpha)]
        assert np.allclose(moments, [marginal,marginal,corr])
        assert np.isclose(signed_mean, marginal*(b-a)/2+alpha*corr)
        # Compare a true projective initial carbon receipt with the two-branch meter.
        measured = signed * (n_b[:,None]==n_b[None,:])
        assert np.isclose(interferometer(np.pi*n_b, swap, measured).imag, 0.)
        out[model] = {
            "active_source_sign_probabilities":probabilities,
            "carbon_change_and_stabilizer_mean_per_source":signed_mean,
            "carbon_change_mean":mean,
            "mean_energy_changes_H_C_W_in_joule_per_model_source":
                (mean*h*np.array([-freq[0],freq[1],freq[0]-freq[1]])).tolist(),
            "stabilizer_score_per_source":k,
            "meter_y_at_pi":unsigned, "meter_y_times_partner_at_pi":joint,
            "meter_y_times_partner_with_projective_initial_read":0.,
            "full_heat_and_partner_fourier_weights_order_minus1_minusHalf_0_plusHalf_plus1":
                [marginal*a/2,-alpha*corr,marginal*lam/2,alpha*corr,marginal*b/2]}
    geometry = cfg["proper_time_example"]
    span_rate = (geometry["assumed_uniform_g_m_s2"] * geometry["spread_of_arm_height_differences_m"]
                 / geometry["speed_of_light_m_s"]**2)
    phase_rate = 2*np.pi*freq[0]*span_rate
    phase = phase_rate*geometry["dwell_per_echo_window_s"]
    d = 2*np.pi*0.13*(freq[0]*n_a + freq[1]*n_b + (freq[0]-freq[1])*n_w)
    assert np.isclose(interferometer(d,swap,source), 1.)
    return {"model_measurements":out, "page":page,
            "conditional_proper_time_readout":{
                "largest_phase_per_window_rad": phase,
                "min_dwell_per_window_for_pi_days": np.pi/phase_rate/86400,
                "difference_between_two_partner_quadratures_at_largest_phase":
                    2*abs(alpha)*(1-v*v)*abs(np.sin(phase/2))}}


def clean(value):
    if isinstance(value, dict):
        return {key:clean(item) for key,item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(format(value,".10g"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    result = clean(compute(json.loads((HERE/"inputs.json").read_bytes())))
    if cli.parse_args().check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("2215 verified source, current, partner and recoverable record on the same material.")
    else:
        print(json.dumps(result, indent=2))
