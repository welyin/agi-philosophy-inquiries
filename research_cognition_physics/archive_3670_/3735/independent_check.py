"""An independent ES counter, tag latency, and a coarse-environment witness."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def marker_examples(probs):
    p, q = np.asarray(probs)
    cap = float(np.sqrt(p*q).sum())
    examples = []
    for hidden_overlap, phases in [(1, [0, 0]), (1, [0, math.pi]), (0, [0,0]), (0.5, [0, math.pi/2])]:
        histories = []
        for j in range(len(p)):
            vec = np.zeros((2,2,2), dtype=complex)   # partner, outgoing flavor, hidden record
            vec[0,0,0] = math.sqrt(p[j]/2)
            vec[1,1] = (np.exp(1j*phases[j]) * math.sqrt(q[j]/2) *
                        np.array([hidden_overlap, math.sqrt(1-hidden_overlap**2)]))
            wave = vec.reshape(4,2)
            histories.append(wave @ wave.conj().T)
        joint = np.sum(histories,axis=0)
        assert np.isclose(np.trace(joint), 1)
        tag = [float(a.trace().real) for a in histories]
        off = [a[0,3] for a in histories]
        actual = float(2*abs(sum(off)))
        corrected = float(2*sum(abs(x) for x in off))
        negativity = float(-min(np.linalg.eigvalsh(joint.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4))))
        assert np.isclose(actual,2*negativity) and corrected < cap + 1.e-12
        examples.append({"hidden_overlap":hidden_overlap,"bin_phase_rad":phases,"tag_marginal":tag,
                         "phase_unresolved_visibility":actual,"best_known_per_bin_correction_visibility":corrected,
                         "unconditioned_negativity":negativity})
    return {"two_bin_marker_visibility_ceiling":cap,"examples":examples}


def compute():
    a=read("independent_inputs.json")
    main=read(a["first_target"])
    mat=read(a["material"])
    r=main["heavy_water_radius_cm"]
    mol=mat["heavy_water_tonnes"]*1.e6/mat["molar_mass_g"]
    column=mat["N_A"]*mol*a["electrons_per_D2O"]/(4*math.pi*r**3/3) * (2*r)
    energy=(main["source_energy_domain_MeV"][1]-main["deuteron_breakup_MeV"])*1.e-3
    m=a["electron_mass_GeV"]
    left=0.5+a["sin2thetaW_benchmark"]
    right=a["sin2thetaW_benchmark"]
    pref=2*a["GF_GeV_minus2"]**2*m/math.pi * a["hbarc_GeV_cm"]**2
    upper=pref*(left**2+right**2)*energy
    endpoint=2*energy**2/(m+2*energy)
    def integrated_spectrum(t):
        return pref*((left**2+right**2)*t - right**2*t*t/energy
                     +right**2*t**3/(3*energy**2)-left*right*m*t*t/(2*energy**2))
    all_recoils=integrated_spectrum(endpoint)
    above=all_recoils-integrated_spectrum(a["true_recoil_window_demo_MeV"]*1.e-3)
    p=-math.expm1(-column*upper)
    ns=main["first_salt_signal_center"]
    latency=a["salt_centre_mean_capture_ms"]*1.e-3
    tof=0.02*r/a["c_m_per_s"]
    assert 0 < above < all_recoils < upper and ns*p < 1.e-12 and latency/tof>1.e5
    return {**marker_examples(a["marker_probabilities_given_state"]),
            "electron_through_diameter_cm_minus2":column, "emergent_energy_max_MeV":1000*energy,
            "pointwise_tree_ES_cross_section_upper_cm2":upper,
            "at_max_energy_full_tree_cross_section_cm2":all_recoils,
            "at_max_energy_tree_above_true_recoil_threshold_cm2":above,
            "ES_second_hit_per_first_upper":p, "ES_upper_per_2010_tags":ns*p,
            "ES_upper_per_inferred_primary_NCs":ns*p/main["first_capture_efficiency"],
            "salt_tag_mean_at_center_seconds":latency,"light_crossing_seconds":tof,
            "tag_delay_in_diameter_crossings":latency/tof,"mean_delay_light_distance_km":latency*a["c_m_per_s"]/1000}


def stable(x):
    if isinstance(x,dict): return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list): return [stable(v) for v in x]
    if isinstance(x,float): return 0. if x==0 else float(format(x,".11g"))
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    record=stable(compute())
    if args.check:
        if record != read("independent_results.json"):
            raise SystemExit("3735 independent mismatch")
        print("3735 independent: OK")
    else:
        (ROOT/"independent_results.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
