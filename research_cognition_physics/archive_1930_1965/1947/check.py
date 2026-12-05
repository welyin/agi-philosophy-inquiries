"""Free and bound magneto-optical lines, published text and signed mixing controls."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def printed_resonances(sample):
    e = 1.602176634e-19
    h = 6.62607015e-34
    c = 299792458.
    m0 = 9.1093837139e-31
    w = sample["reported_FIR_wavenumber_low_cm_inverse"]
    fields = sample["reported_resonance_fields_T"]
    masses = {key:e*B/(2*math.pi*c*100*w*m0) for key,B in fields.items()}
    b1, b2 = fields["electron"],sample["reported_high_electron_field_T"]
    observed = sample["reported_FIR_wavenumber_high_cm_inverse"]
    predicted = w*b2/b1
    db = sample["assumed_rounding_for_printed_fields_T"]
    dw = sample["assumed_rounding_for_printed_wavenumbers_cm_inverse"]
    low,high = (w-dw)*(b2-db)/(b1+db),(w+dw)*(b2+db)/(b1-db)
    assert low < observed < high
    return {"secant_masses_in_bare_electron_units_at_respective_B":masses,
            "high_electron_prediction_constant_mass_cm_inverse":predicted,
            "high_electron_observation_minus_prediction_cm_inverse":observed-predicted,
            "prediction_under_rounding_only_cm_inverse":[low,high],
            "one_cm_inverse_meV":h*c*100/e*1000,"one_cm_inverse_THz":c*100/1e12}


def branch_tests(config, units):
    gap = config["published_20nm_plus3over2_comparison"]["nominal_magnitude_for_scale_not_exact_datapoint_cm_inverse"]
    model = config["countermodel"]
    upper_offset = model["unobserved_satellite_detuning_above_bare_pplus_cm_inverse"]
    base,delta = model["illustrative_unknown_common_line_baseline_and_cr_difference_cm_inverse"]
    viable = math.sqrt(gap*(upper_offset+gap))
    H = np.array([[base,0,0],[0,base+delta,viable],[0,viable,base+delta+upper_offset]])
    levels, vectors = np.linalg.eigh(H)
    satellite = float(vectors[1,-1]**2)
    assert np.isclose(levels[1]-levels[0],delta-gap)
    assert np.isclose(satellite,gap/(upper_offset+2*gap))
    assert np.isclose(levels[-1]-(base+delta+upper_offset),gap)
    for common in (0.,30.,100.):
        for mix in (0.,2.,10.,viable):
            eig=np.linalg.eigvalsh(np.array([[base+common,mix],[mix,base+common+delta]]))
            assert eig[1]-eig[0] >= delta-1e-12
    return {"published_nearly_10_scale_meV":gap*units["one_cm_inverse_meV"],
            "published_nearly_10_scale_THz":gap*units["one_cm_inverse_THz"],
            "illustrative_per_line_operator_norm_needed_if_no_free_line_bias_cm_inverse":gap/2,
            "countermodel": {"unmeasured_p_to_extra_coupling_cm_inverse":viable,
                             "observable_p_splitting_cm_inverse":float(levels[1]-levels[0]),
                             "free_line_difference_cm_inverse":delta,
                             "satellite_distance_above_observed_pplus_cm_inverse":float(levels[-1]-levels[1]),
                             "satellite_fraction_of_bare_squared_dipole":satellite,
                             "main_fraction_of_bare_squared_dipole":1-satellite}}


def normalize(node):
    if isinstance(node,dict):
        return {k:normalize(v) for k,v in node.items()}
    if isinstance(node,list):
        return [normalize(v) for v in node]
    if isinstance(node,float):
        return float(f"{node:.10g}")
    return node


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    printed=printed_resonances(data["same_12p5nm_sample"])
    out=normalize({"same_sample_text_numbers":printed,"bound_doublet_test":branch_tests(data,printed)})
    wire=json.dumps(out,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8"))!=out:
            raise SystemExit("Stored 1947 results differ")
    else:
        path.write_text(wire,encoding="utf-8")
    print("1947 magnetoexciton and cyclotron comparison",hashlib.sha256(wire.encode()).hexdigest()[:12])
