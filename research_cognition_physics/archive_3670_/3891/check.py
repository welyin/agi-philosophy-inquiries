"""Four isotope substitutions of the same Fe-picket-fence CO complex, Table I."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def feasible_participation(peaks, mass_losses, tolerance):
    """Exactly eliminate one positive wavenumber normalization for a material."""
    lo, hi = 0.0, 1.0
    for i, vi in enumerate(peaks):
        lower_sq = (vi - tolerance)**2
        for j, vj in enumerate(peaks):
            upper_sq = (vj + tolerance)**2
            a = upper_sq*mass_losses[i] - lower_sq*mass_losses[j]
            b = upper_sq - lower_sq
            if a > 0:
                hi = min(hi, b/a)
            elif a < 0:
                lo = max(lo, b/a)
            elif b < 0:
                return [1.0, 0.0]
    return [lo, hi]


def predicted(peaks, mass_losses, fraction):
    return [peaks[0] * math.sqrt(1 - fraction * q) for q in mass_losses]


def best_allowance_at_fixed_fraction(peaks, mass_losses, fraction):
    multipliers = [math.sqrt(1-fraction*q) for q in mass_losses]
    return max((v*tj - w*ti)/(ti+tj) for v, ti in zip(peaks, multipliers)
               for w, tj in zip(peaks, multipliers))


def run(data):
    m = data["mass_u"]
    masses = [m["C"][ic] + m["O"][io] for ic, io in data["isotope_indices"]]
    q = [1 - masses[0]/mass for mass in masses]
    x_fe = m["Fe_natural_average"] / (m["Fe_natural_average"] + masses[0])
    table = data["FeII_TpivPP_CO_peaks_cm_inverse"]
    training = table["N-MeIm"]
    x_anchors = (1 - (training[-1] / training[0])**2)/q[-1]
    def effective_mass(x):
        return masses[0] * x / (1-x)
    result = {"mass_loss_coordinates": q, "bare_fe_fraction": x_fe,
              "NMeIm_two_anchor_fraction": x_anchors,
              "NMeIm_effective_mass_u": effective_mass(x_anchors), "ligands": {}}
    bounds = []
    for ligand, peaks in table.items():
        fixed = predicted(peaks, q, x_fe)
        transfer = predicted(peaks, q, x_anchors)
        joint = feasible_participation(peaks, q, data["accuracy_cm_inverse"])
        bounds.append(joint)
        both_first_order = (1/peaks[1]**2 + 1/peaks[2]**2 - 1/peaks[0]**2)**-0.5
        low_iron, high_iron = data["Fe_mass_sensitivity_range_u"]
        result["ligands"][ligand] = {
            "joint_fraction_interval_one_cm": joint,
            "bare_fe_predicted": fixed,
            "bare_fe_pred_minus_observed": [u-v for u,v in zip(fixed,peaks)],
            "minimum_all_peak_allowance_for_bare_fe": best_allowance_at_fixed_fraction(peaks,q,x_fe),
            "double_label_bare_fe_prediction_for_extreme_Fe_masses":
                [predicted(peaks,q,v/(v+masses[0]))[-1] for v in [low_iron,high_iron]],
            "frozen_effective_mass_predictions": transfer,
            "frozen_effective_mass_pred_minus_observed": [u-v for u,v in zip(transfer,peaks)],
            "fixed_displacement_mode_from_two_single_labels_double_prediction": both_first_order,
            "mean_label_kinetic_participations_on_respective_single_substitution_paths": [
                -2*math.log(peaks[i]/peaks[0])/math.log(m[atom][1]/m[atom][0])
                for i,atom in [(1, "C"),(2, "O")]]
        }
    common = [max(b[0] for b in bounds), min(b[1] for b in bounds)]
    assert 0 < common[0] <= common[1] < x_fe
    mid = sum(common)/2
    result["all_eight_peaks_one_cm_joint_fraction_interval"] = common
    result["joint_effective_mass_interval_u"] = [effective_mass(v) for v in common]
    result["joint_fraction_witness"] = mid
    for ligand, peaks in table.items():
        tolerance = data["accuracy_cm_inverse"]
        factors = [math.sqrt(1-mid*v) for v in q]
        scale_lo = max((v-tolerance)/f for v,f in zip(peaks,factors))
        scale_hi = min((v+tolerance)/f for v,f in zip(peaks,factors))
        assert scale_lo <= scale_hi
        scale = (scale_lo+scale_hi)/2
        result["ligands"][ligand]["separate_scale_for_joint_witness_cm_inverse"] = scale
        result["ligands"][ligand]["joint_witness_max_abs_residual"] = max(
            abs(v-scale*f) for v,f in zip(peaks,factors))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    result = run(inputs)
    target = HERE / "results.json"
    if args.check:
        def agrees(x, y):
            if isinstance(x, dict):
                return x.keys() == y.keys() and all(agrees(x[k],y[k]) for k in x)
            if isinstance(x, list):
                return len(x)==len(y) and all(agrees(u,v) for u,v in zip(x,y))
            return math.isclose(x,y,rel_tol=2e-12,abs_tol=5e-12)
        assert agrees(result,json.loads(target.read_text(encoding="utf8")))
        print("3891 main check OK")
    else:
        target.write_text(json.dumps(result,indent=2) + "\n",encoding="utf8")
