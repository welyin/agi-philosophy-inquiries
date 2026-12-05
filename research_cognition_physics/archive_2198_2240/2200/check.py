"""H2+ optical intervals, absolute mass comparison and a tagged seven-window null."""
import argparse
import hashlib
import itertools
import json
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 48
HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
prior = json.loads((HERE / cfg["mass_and_SI_scale_prior"]).read_text(encoding="utf-8"))
PPT = D(10)**12


def bounds(value, radius):
    return value-radius, value+radius


def compute():
    opt, mass, run = cfg["optical"], cfg["mass"], cfg["design"]
    h = D(prior["units"]["h_J_s"])/D(prior["units"]["elementary_charge_C"])
    c = D(prior["units"]["c_m_s"])
    uc2, duc2 = map(D, prior["units"]["u_c2_eV"])
    (p, dp), (d, dd), (e, de) = [
        tuple(map(D, prior["masses_u"][j])) for j in ("p", "d", "e")]
    r0, dr0 = map(D, mass["older_R00"])
    fundamental, dnu = map(D, opt["w01_cm-1"])
    nu_a, dnu_a = fundamental*100*c, dnu*100*c
    f, df = map(D, opt["f13_kHz"])
    nu_b, dnu_b = f*1000, df*1000
    z0, z1, dz = map(D, opt["doran_table_II_cm-1"])
    assert abs(z1-z0+dz-fundamental) < D("0.000001")
    r = nu_b/nu_a
    ratio_interval = [num/den for num, den in [
        (nu_b-dnu_b, nu_a+dnu_a), (nu_b+dnu_b, nu_a-dnu_a)]]
    early, early_width = map(D, opt["f13_2024_MHz"])
    actual_offset = early - nu_b/D(10)**6
    assert abs(actual_offset) < early_width
    unit_factor = h*PPT/(uc2*d)
    gap_ab, gap_bc = nu_a*unit_factor, nu_b*unit_factor
    rotational = D(opt["ground_N0_to_N2_cm-1"][0])*100*c*unit_factor

    binding = D(mass["H2plus_binding_theory_cm-1"])*100*c*h
    m0 = 2*p+e-binding/uc2
    predicted = d/m0
    predicted_box = [y/(2*x+z-binding/u) for x,y,z,u in itertools.product(
        bounds(p,dp), bounds(d,dd), bounds(e,de), bounds(uc2,duc2))]
    observed_binding = (2*p+e-d/r0)*uc2
    observed_box = [(2*x+z-y/rr)*u for x,y,z,rr,u in itertools.product(
        bounds(p,dp),bounds(d,dd),bounds(e,de),bounds(r0,dr0),bounds(uc2,duc2))]
    assert min(observed_box) < binding < max(observed_box)
    r_raw = D(mass["old_uncorrected_R"])
    corrected = r_raw+sum(map(D, mass["table_III_ppt"]))/PPT
    assert abs(corrected-r0)*PPT <= D("0.5")
    assert sum(mass["ground_sequences"]) == 33

    w = (3+4*r)/(9*r)
    weights = [r*w/2, -(1+r)/2, D(".5"), r*(1-w),
               D(".5"), -(1+r)/2, r*w/2]
    assert 0 < w < 1
    def contrast(levels):
        return sum(a*b for a,b in zip(weights,levels))
    times = list(map(D,run["times"]))
    for k in range(4):
        powers = [D(1) if k == 0 else t**k for t in times]
        assert abs(contrast(powers)) < D("1e-43")
    def signal(anomaly):
        levels = {"A": D(0), "B": gap_ab, "C": gap_ab+(1+anomaly)*gap_bc}
        return [levels[s]+123+2*t-7*t*t+9*t**3 for s,t in zip(run["states"],times)]
    assert abs(contrast(signal(D(0)))) < D("1e-42")
    anomaly = D(run["nonuniversal_fraction"])
    defect = contrast(signal(anomaly))
    assert abs(defect-anomaly*gap_bc) < D("1e-42")
    amplification = sum(map(abs,weights))
    assert abs(amplification - 2*(1+r)) < D("1e-44")
    eps = D(run["example_per_slot_bound_ppt"])
    assert abs(contrast([eps if x>0 else -eps for x in weights])-eps*amplification) < D("1e-44")
    for center in (D(0),D(".4"),D(1),D("2.1")):
        assert abs(contrast([123+center*v for v in signal(D(0))])) < D("1e-41")
    coeff_error = max(abs(k-r) for k in ratio_interval)*gap_ab
    sigma_scale = (sum(a*a for a in weights)).sqrt()
    return {
      "fundamental_Hz":nu_a,"Doran_table_II_recombined_cm-1":z1-z0+dz,
      "overtone_Hz":nu_b,"older_optical_minus_new_MHz":actual_offset,
      "mass_test_slope":r,"slope_marginal_rectangle":ratio_interval,
      "two_optical_energies_eV":[h*nu_a,h*nu_b],
      "inverse_CFR_differences_ppt":[gap_ab,gap_bc],
      "if_N2_instead_of_N0_ground_shift_ppt":rotational,
      "ground_ref":{"external_prediction_R00":predicted,"predicted_R00_box":[min(predicted_box),max(predicted_box)],
         "observed_minus_predicted_ppt":(r0-predicted)*PPT,"instrument_corrected_from_printed":corrected,
         "binding_from_mass_eV":observed_binding,"binding_mass_box_eV":[min(observed_box),max(observed_box)],
         "comparison_binding_QED_eV":binding},
      "seven_window_test":{"A_outer_fraction":w,"weights":weights,"fourth_moment":contrast([t**4 for t in times]),
         "adversarial_error_multiplier":amplification,"independent_equal_sigma_multiplier":sigma_scale,
         "at_declared_error_halfwidth_ppt":amplification*eps,"slope_only_error_ppt_at_nominal_first_gap":coeff_error,
         "second_gap_10pct_anomaly_ppt":defect,
         "per_slot_for_nominal_exclusion_ppt":defect/amplification,
         "per_slot_for_disjoint_two_prediction_boxes_ppt":defect/(2*amplification)}
    }


def serialized(value):
    if isinstance(value, dict):
        return {k:serialized(v) for k,v in value.items()}
    if isinstance(value, list):
        return [serialized(v) for v in value]
    return format(value, ".18g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = json.dumps(serialized(compute()),indent=2,sort_keys=True)+"\n"
    path = HERE / "results.json"
    if args.check:
        assert path.read_text(encoding="utf-8") == payload
    else:
        path.write_text(payload,encoding="utf-8")
    print("2200 optical/inertial H2+ PASS", hashlib.sha256(payload.encode()).hexdigest()[:12])
