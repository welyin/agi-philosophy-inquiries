"""Antihydrogen and ionic reference audit. Decimal ratios protect the ppt offsets."""
import argparse
import hashlib
import itertools
import json
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 48
D = Decimal
ONE = D(1)
R = D("1836.15267343")
PPT = D("1e-12")
PPB = D("1e-9")


def optical(x, y, u, v):
    return (R+1)*u*v / (R*u+v) * (x*y)**2


def root(func, low, high):
    assert func(low)*func(high) < 0
    for _ in range(145):
        mid = (low+high)/2
        if func(mid)*func(low) <= 0:
            high = mid
        else:
            low = mid
    return (low+high)/2


def unlocked(x, trap=ONE, line=ONE):
    u = trap * x
    return line*R*u / ((R+1)*u*x**4-line)


def ps_ratio(x,v):
    return 2*x*x*v/(1+v)


def calculate():
    sum_proxy = 1 + D(".00108923404299") - D(".00000001449306") - D(".00000000080381") + D("7.689e-12")
    proxy = D("1.00108921875380")
    assert abs(sum_proxy-proxy) < D("2e-14")
    anti, hydrogen = D("2466061103079.4"),D("2466061103080.3")
    line = anti/hydrogen
    widths = D("5.4"),D(".6")
    optical_box = ((anti-widths[0])/(hydrogen+widths[1]),(anti+widths[0])/(hydrogen-widths[1]))
    measured_trap = ONE+3*PPT
    output = {"reference":{"effective_proton_to_Hminus_ratio":str(proxy),
                            "reconstructed_from_rounded_terms":str(sum_proxy),
                            "pol_shift_ppt":7.689,"pol_shift_uncertainty_ppt":0.018,
                            "neglecting_polarizability_shift_in_units_of_16ppt":D("7.689")/16},
              "antihydrogen_dd_2018":{"observed_kHz":str(anti),"field_matched_H_kHz":str(hydrogen),
                            "difference_kHz":anti-hydrogen,"central_fractional_ppt":(line-1)/PPT,
                            "marginal_box_ppt":[(a-1)/PPT for a in optical_box]},
              "neutrality_2016_abs_e_units_one_reported_width":7.1e-10}
    examples = []
    for delta in ["0","1e-8"]:
        x = ONE+D(delta)
        v = unlocked(x,measured_trap,line)
        u = measured_trap*x
        assert abs(optical(x,x,u,v)-line) < D("1e-44")
        examples.append({"common_abs_charge_offset_ppb":(x-1)/PPB,
                         "antiproton_mass_offset_ppb":(u-1)/PPB,
                         "positron_mass_offset_ppb":(v-1)/PPB,
                         "inverse_positron_qm_offset_ppb":(v/x-1)/PPB,
                         "positronium_gross_shift_ppb":(ps_ratio(x,v)-1)/PPB})
    output["leading_Coulomb_neutral_family"] = examples
    # Same uncooled sample; use the offsets relative to H at that run's own B.
    obs_d,obs_c = D("2466061103082.3"),D("2466061707383.3")
    hd,hc = obs_d-D("2.3"),obs_c+D("1.3")
    output["ALPHA_2025_table_2_run1_holdout"] = {
        "observed_c_minus_d_kHz":obs_c-obs_d,"H_reference_c_minus_d_kHz":hc-hd,
        "residual_after_one_multiplicative_dd_scale_kHz":obs_c-obs_d*hc/hd,
        "experimental_width_envelope_kHz":D("6.3")+D("5.8")*hc/hd}
    # Reference point exactly 1 in order to distinguish algebra from fit errors.
    alt = root(lambda x: R*x*(x-1)*(x+1)**2 + x**4+x**3+x**2+x+1,D(".99"),ONE)
    altv = unlocked(alt)
    assert abs(ps_ratio(alt,altv)-1)<D("1e-40")
    output["positronium"] = {"neutral_family_log_derivative_at_standard":-D(5)/(2*R),
                             "secondary_exact_gross_level_solution_charge":alt,
                             "secondary_inverse_lepton_qm_offset":altv/alt-1,
                             "Fee_1993_measurement_MHz":1233607216.4,"Fee_width_MHz":3.2,
                             "separation_for_10ppb_perturbation_Hz":
                                 (examples[1]["positronium_gross_shift_ppb"]-
                                  examples[0]["positronium_gross_shift_ppb"])*PPB*D("1233607216.4e6")}
    corners = []
    for A,B,d,c in itertools.product((measured_trap-16*PPT,measured_trap+16*PPT),
                                      (ONE-D("1.3e-7"),ONE+D("1.3e-7")),
                                      (-D(".71e-9"),D(".71e-9")),optical_box):
        x = root(lambda x: optical(x,x+d,A*x,B*(x+d))-c,D(".99"),D("1.01"))
        corners.append(x)
    output["charge_offset_ppb_in_leading_model_one_marginal_boxes"] = [(op(corners)-1)/PPB for op in (min,max)]
    return output


def format_result(obj):
    if isinstance(obj,Decimal):
        return float(f"{obj:.13g}")
    if isinstance(obj,list):
        return [format_result(value) for value in obj]
    if isinstance(obj,dict):
        return {key:format_result(value) for key,value in obj.items()}
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=format_result(calculate())
    path=Path(__file__).with_name("independent_results.json")
    encoded=json.dumps(result,indent=2)+"\n"
    if args.check:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ")
    else:
        path.write_text(encoded,encoding="utf-8")
    print(hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12])
