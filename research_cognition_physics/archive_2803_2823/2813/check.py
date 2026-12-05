"""Uniform physical error budget with a finite recoil source and an open-space packet."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert (HERE/cfg["parent"]).is_file()
    eps=cfg["support_radius"]; T=cfg["latest_time"]; m=cfg["m"]
    p=cfg["p0"]; E=cfg["E0"]; nu=cfg["coherence"]
    a=m*p/(4*E)
    dp=2*eps
    recoil=dp*(cfg["recoil_momentum_radius"]+dp)/cfg["recoil_mass"]
    dw=dp+recoil
    packet_state_error=cfg["recoil_gradient_norm"]*dp+cfg["fine_energy_gradient_norm"]*dw+2*T*eps
    cut=2*(cfg["signal_gradient_bound"]+cfg["mode_rotation_gradient_bound"])/cfg["readout_cutoff"]
    prob_error=2*packet_state_error+2*cut
    ideal=4*nu*a*math.cos(math.pi/12)
    # Sum of the absolute three reconstructed coefficients is at most 1.5.
    material_lower=ideal-4*1.5*prob_error-cfg["thermal_row_error_budget_source_units"]
    assert material_lower>.39
    fine_overlap_loss=(cfg["fine_energy_gradient_norm"]*2*eps)**2/2
    flux_error=4*nu*(eps/4+2*T*a*eps+a*fine_overlap_loss)
    flux_lower=ideal-flux_error
    assert flux_lower>.434
    # Off-axis spin/helicity-independent expression for the precise source form factor.
    rng=np.random.default_rng(2813)
    k=rng.normal(size=(1000,3))
    k/=np.linalg.norm(k,axis=1)[:,None]
    k*=eps*rng.random(1000)[:,None]
    k[:,2]+=p
    Ek=np.sqrt(m*m+(k*k).sum(axis=1))
    coeff=m*k[:,2]/(4*Ek)
    assert np.max(np.abs(coeff-a))<=eps/4
    assert np.max(np.abs(Ek-E))<=eps
    return {key:round(value,14) for key,value in {
        "full_reference_recoil_energy_change_bound":recoil,"fine_energy_shift_bound":dw,
        "global_pair_vector_error_upper":packet_state_error,"normalized_pickup_vector_error_upper":cut,
        "per_occupation_probability_error_upper":prob_error,"four_ticket_material_contrast_lower":material_lower,
        "integrated_trial_flux_contrast_lower":flux_lower,"ideal_box_contrast_lower":ideal,
        "mean_initial_nominal_pump_energy":sum(cfg["finite_pump_initial_rungs"])*2*E/4,
        "extra_reserve_mean_internal_energy_initial":1.5}.items()}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    data=run();out=HERE/"results.json"
    if ap.parse_args().write:out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:assert data==json.loads(out.read_text(encoding="utf8"))
    print("2813: open-space transfer with both recoil and variable pair energy")
