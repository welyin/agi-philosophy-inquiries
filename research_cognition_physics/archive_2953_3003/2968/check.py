"""Microwave shot-noise energy account and separate optical correlation holdout."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
KB = 1.380649e-23
TAU = 2.0 * math.pi


def evaluate(data):
    m = data["microwave"]
    fc, fm = m["cavity_frequency_Hz"], m["membrane_frequency_Hz"]
    omega, kappa = TAU * fm, TAU * m["cavity_linewidth_Hz"]
    gamma, g = TAU * m["intrinsic_linewidth_Hz"], TAU * m["vacuum_coupling_Hz_weak_noise_thermometry"]
    mass = m["mass_kg"]
    incident = m["power_W_at_high_drive"]
    nth = m["bath_occupation_reported"]
    photon_flux = incident / (H * fc)
    nc = 4.0 * photon_flux / kappa
    side_rate = g*g * nc * kappa / ((kappa/2)**2 + omega**2)
    n = nth + side_rate/gamma
    psql = H*fc * gamma * (kappa**2 + 4*omega**2) / (64*g*g)
    paper_psql = m["SQL_power_W_from_authors_calibration"]
    assert math.isclose(side_rate/gamma, incident/(4*psql), rel_tol=1e-14)
    xzp2 = H/(TAU*2*mass*omega)
    szp = 4*xzp2/gamma  # paper uses S_zp = 2 hbar/(m Omega Gamma)
    assert math.isclose(szp,2*H/TAU/(mass*omega*gamma))
    eta = m["homodyne_efficiency"]
    imp = szp * psql/(2*eta*incident)
    heat = H*fm*side_rate
    readout_n = m["high_drive_quanta_reported"]
    linewidth_tol = m["relative_linewidth_change_max"]
    loss = m["intrinsic_loss_fraction_max"]
    delta = m["residual_detuning_at_high_drive_as_fraction_of_kappa_max"]*kappa
    # Prefactor for the Stokes rate contains the detuned intracavity number and
    # cavity susceptibility at the lower sideband. Independent extrema bound both.
    d0 = (kappa/2)**2 + omega**2
    rate_low = (1-loss)/(1+(2*delta/kappa)**2)*d0/((kappa/2)**2+(omega+delta)**2)
    rate_high = d0/((kappa/2)**2+(omega-delta)**2)
    occupation_range = [(nth+side_rate/gamma*rate_low)/(1+linewidth_tol),
                        (nth+side_rate/gamma*rate_high)/(1-linewidth_tol)]
    force_level = math.sqrt(4*mass*(H/TAU)*omega*side_rate)
    bath_equiv = (H*fm/KB)/math.log1p(1.0/readout_n)
    microwave = dict(derived_SQL_power_W=psql, reported_derived_SQL_power_W=paper_psql,
                     incident_photons_per_s=photon_flux,
                     coherent_cavity_photons=nc, Stokes_rate_per_s_per_n_plus_one=side_rate,
                     predicted_excess_quanta=side_rate/gamma, predicted_total_quanta=n,
                     predicted_total_using_paper_SQL=nth+incident/(4*paper_psql),
                     observed_total_quanta=readout_n, relative_prediction_minus_readout=n/readout_n-1,
                     predicted_backaction_over_thermal_dB=10*math.log10((n-nth)/nth),
                     observed_rounded_dB=m["high_drive_dB_reported"],
                     observed_equivalent_bath_K_if_zero_drive_force=bath_equiv,
                     bath_Bose_occupation_using_exact_T=1/math.expm1(H*fm/(KB*m["temperature_K"])),
                     line_detuning_and_loss_sensitivity_only=occupation_range,
                     resonance_force_amplitude_spectral_density_N_per_sqrtHz=force_level,
                     predicted_imprecision_m2_per_Hz=imp, observed_imprecision_m2_per_Hz=m["high_drive_imprecision_m2_per_Hz_reported"],
                     inferred_intrinsic_bath_power_from_measured_area_W=H*fm*gamma*(readout_n-nth),
                     nominal_net_drive_to_mode_W=heat, predicted_heat_to_incident_power_ratio=heat/incident,
                     Stokes_red_photons_per_s=side_rate*(n+1),
                     anti_Stokes_blue_photons_per_s=side_rate*n,
                     required_relative_each_side_rate_for_net_sign=1/(2*n+1),
                     effective_G_over_2pi_Hz_per_m=m["vacuum_coupling_Hz_weak_noise_thermometry"]/math.sqrt(xzp2))
    p = data["optical"]
    f, df = p["shot_fraction"]
    e, de = p["postcavity_efficiency"]
    k = p["output_fraction"]
    measured = p["measured_squared_normalized_cross_coherence"]
    optical = dict(approximate_peak_prediction=f*e*k,
                   product_of_input_intervals=[(f-df)*(e-de)*k,(f+df)*(e+de)*k],
                   published_peak=measured, inferred_force_fraction_if_simple_model=measured/(k*e),
                   inferred_interval_efficiency_width_only=[measured/(k*(e+de)),measured/(k*(e-de))],
                   phase_offset_if_pure_classical_vs_pure_shot_deg=math.degrees(math.atan2(2*p["mechanical_frequency_Hz"],p["cavity_linewidth_Hz"])),
                   ambient_uncorrelated_force_covariance_prediction=0.0)
    assert optical["product_of_input_intervals"][0] < measured < optical["product_of_input_intervals"][1]
    assert occupation_range[0] < readout_n < occupation_range[1]
    assert abs(microwave["predicted_backaction_over_thermal_dB"]-m["high_drive_dB_reported"]) < .5
    return {"microwave": microwave, "optical": optical}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-12,abs_tol=0.0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write",action="store_true")
    modes.add_argument("--check",action="store_true")
    result=evaluate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    else:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("2968: two separate membrane holdouts and mechanical energy account verified")
