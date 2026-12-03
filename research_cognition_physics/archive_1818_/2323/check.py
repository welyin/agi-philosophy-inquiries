"""Map published two-cloud summaries to passive and putative reverse-source sensitivities."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def sig(x):
    return float(f"{x:.10g}")


def calculate():
    cfg = load("inputs.json")
    old = load(cfg["old_rubidium_data"])
    setup = old["Rosi"]
    atom_mass = old["approx_neutral_ground_mass_u"]["Rb"]*old["u_kg_for_sensitivity"]
    gap = old["h_J_s"]*old["frequency_Hz"]["Rb"]
    delta_mass = gap/old["c_m_s"]**2
    n = cfg["published_prepared_atoms_approx"]
    d = cfg["published_cloud_spacing_approx_m"]
    g = cfg["illustrative_earth_g_m_s2"]
    k = 2*math.pi/(cfg["D2_reference_wavelength_nm"]*1e-9)
    tau = setup["two_T_s"]/2
    phase_per_g = 2*setup["Bragg_order"]*k*tau**2*g
    source_acc = cfg["G_m3_kg_s2"]*n*delta_mass/d**2
    chi = source_acc/g
    reported_noise = setup["phase_noise_bound_abs_r"]
    pure = setup["common_detector_eta_pure"]
    tagged = setup["state_resolved_eta"]
    max_abs_each = [abs(center)+width for center,width in (pure,tagged)]
    widths = cfg["published_table1_in_1e_minus_9"]
    quad = np.linalg.norm(widths)
    # Swap-invariant clock models agree on the old Hilbert sector, to all orders.
    # In the new doublet a neutral, traceless response can have either phase.
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1.,-1.])
    q = np.zeros((4,4),dtype=complex)
    s = np.zeros_like(q)
    q[2:,2:],s[2:,2:] = y,z
    extra = (np.kron(q,s)+np.kron(s,q))/2
    swap = np.eye(16).reshape(4,4,4,4).swapaxes(0,1).reshape(16,16)
    np.testing.assert_allclose(swap@extra@swap,extra,atol=1e-12)
    old_legs = [4*i+j for i in range(4) for j in range(4) if i<2 or j<2]
    assert np.max(abs(extra[:,old_legs]))==0
    def ket(v):
        return np.r_[np.zeros(2),v]
    yplus = ket(np.array([1,1j])/np.sqrt(2))
    zplus = ket([1.,0.])
    zy = np.kron(zplus,yplus)
    assert abs(np.vdot(zy,extra@zy)-.5) < 1e-12
    # Unknown global microwave phase makes all angular moments rotationally
    # invariant. Deterministic quadrature is not a reconstruction of shot records.
    gamma = 2*np.pi*np.arange(128)/128
    brute = np.array([np.mean(np.cos(gamma+ph)**p) for ph in (0,.78) for p in (1,2,3,4)]).reshape(2,4)
    np.testing.assert_allclose(brute, np.tile([0,.5,0,.375],(2,1)),atol=1e-12)
    scales = load(cfg["new_assignment_doublet"])
    assert scales["inventory"]==10 and len(scales["source_components_in_model_energy_units"])==3
    return {
        "round":2323,"quadrature_scale_check_on_table1_in_1e_minus_9":[sig(quad),sig(math.hypot(quad,cfg["other_table1_strict_upper_in_1e_minus_9"]))],
        "one_width_of_tagged_eta_in_m_s2_and_mrad":[sig(tagged[1]*g),sig(tagged[1]*phase_per_g*1e3)],
        "published_r_cap_equivalent_single_shot_phase_amplitude__rms_mrad":[sig(reported_noise*phase_per_g*1e3),sig(reported_noise*phase_per_g*1e3/math.sqrt(2))],
        "uniform_phase_moments_1_to_4":[0,.5,0,.375],
        "unrelated_atom_phase_ideal_ensemble_mean_visibility_rms":sig(1/math.sqrt(n)),
        "formal_linear_sensitivity_rescaling_not_a_new_limit":sig(reported_noise*math.sqrt(n)),
        "rubidium_hyperfine_gap_J":sig(gap),"mass_gap_one_atom_kg":sig(delta_mass),"all_atoms_flipped_increment_kg":sig(n*delta_mass),
        "upstream_acceleration_nominal_m_s2":sig(source_acc),"signal_relative_to_earth_g_chi":sig(chi),
        "upstream_atom_interferometer_phase_rad":sig(chi*phase_per_g),
        "one_spurious_atom_over_full_gap_signal":sig(atom_mass/(n*delta_mass)),
        "nominal_excess_atoms_equivalent_to_full_gap_signal":sig(n*delta_mass/atom_mass),
        "single_reported_width_over_standard_source_increment":sig(tagged[1]/chi),
        "nominal_one_width_magnitude_box_over_chi":sig(sum(max_abs_each)/chi),
        "new_reciprocal_interaction_zero_if_any_leg_in_old_sector":True,
        "new_y_z_product_expectation_per_added_coupling":.5,
        "claims": {"uses_published_experiment":True,"has_per_shot_records":False,"published_active_mass_bound":False}
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if arg.check:
        if out.read_bytes()!=raw:
            raise SystemExit("2323 results mismatch")
    else:
        with out.open("xb") as dest:
            dest.write(raw)
    print("2323",hashlib.sha256(raw).hexdigest()[:12])
