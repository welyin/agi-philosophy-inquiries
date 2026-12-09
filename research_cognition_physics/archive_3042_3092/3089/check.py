"""A mass-to-beta endpoint comparison, preserving atomic charge and molecular recoil."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).parent


def maximum_electron(q_value, parent_rest_eV, electron_rest_eV):
    recoil=q_value*(2*electron_rest_eV+q_value)/(2*parent_rest_eV)
    kinetic=q_value-recoil
    momentum_c=math.sqrt(kinetic*(kinetic+2*electron_rest_eV))
    daughter=parent_rest_eV-electron_rest_eV-q_value
    independent_recoil=momentum_c**2/(math.hypot(daughter,momentum_c)+daughter)
    assert abs(recoil-independent_recoil)<1e-11
    return kinetic,recoil


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    mt,b,c,sp=[cfg[k] for k in ("mass_loop","binding","electron","spectra")]
    atom_delta=mt["delta_atom_eV"]
    chemical=b["D0_T2_eV"]-b["D0_3HeTplus_to_He_neutral_Tplus_eV"]
    total_corr=b["T_ionize_eV"]+chemical
    I_He=b["He3_ionize_wavenumber_cm"]*100*c["h_eVs"]*c["c_m_s"]
    Qm=atom_delta-total_corr
    Qa=atom_delta-I_He
    M=mt["parent_T_atomic_mass_u"]*c["u_eV"]
    E_m,rec_m=maximum_electron(Qm,2*M-b["D0_T2_eV"],c["mass_eV"])
    E_a,rec_a=maximum_electron(Qa,M,c["mass_eV"])
    tracked_sigma=math.hypot(sp["KATRIN_sigma"],mt["sigma_eV"])
    kQ=sp["KATRIN_Q_eV"]
    z=kQ-Qm
    beta=(atom_delta-b["T_ionize_eV"]-kQ)/chemical
    residual=sp["Project8_endpoint_eV"]-E_m
    old=sp["KNM1_observed_endpoint_eV"]+sp["KNM1_recoil_eV"]+sp["KNM1_potential_correction_eV"]
    assert abs(old-sp["KATRIN_KNM1_Q_eV"])<.05
    return {"round":3089,"ionization_3He_eV_from_independent_optics":I_He,
        "check_neutral_mass_gap_eV_using_rounded_u":mt["delta_atom_u"]*c["u_eV"],
        "molecular_net_chemical_binding_difference_eV":chemical,
        "molecular_total_atomic_to_molecular_charge_and_binding_eV":total_corr,
        "molecular_Q_from_mass_eV":Qm,"molecular_electron_endpoint_eV":E_m,
        "molecular_recoil_eV":rec_m,"atomic_Q_eV":Qa,
        "atomic_electron_endpoint_eV":E_a,"atomic_recoil_eV":rec_a,
        "molecular_minus_atomic_Q_eV":Qm-Qa,"molecular_minus_atomic_endpoint_eV":E_m-E_a,
        "corrected_Q_precision_for_one_percent_chemical_coefficient_eV":.01*chemical,
        "KNM4_NOM_observed_Q_minus_predicted_eV":z,
        "KNM4_NOM_difference_in_combined_reported_sigmas":z/tracked_sigma,
        "if_atomic_charge_cost_fixed_and_no_free_potential":{
            "net_molecular_coefficient":beta,"coefficient_unc_mass_and_K_only":
                tracked_sigma/chemical,"no_molecular_binding_discrepancy_eV":
                atom_delta-b["T_ionize_eV"]-kQ,"no_molecular_binding_discrepancy_in_sigma":
                (atom_delta-b["T_ionize_eV"]-kQ)/tracked_sigma},
        "KNM1_reconstructed_Q_eV_from_printed_central_values":old,
        "Project8_frequentist_heldout_endpoint_minus_prediction_eV":residual,
        "Project8_heldout_residual_in_reported_sigma":residual/sp["Project8_sigma_eV"],
        "active_or_passive_gravity_measured_by_these_comparisons":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    computed=run()
    path=HERE/"results.json"
    if check:
        if computed!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("3089 reaction-endpoint results differ")
        print("3089 molecular and atomic reaction-energy accounts verified")
    else:
        path.write_text(json.dumps(computed,indent=2)+"\n",encoding="utf8")
