"""Identify the loaded area with an independent actuator calibration and spare-size contrast."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rubber_response(stretch):
    # Matsuo et al., measured-trace fit, eq. (29). Temperature change in mK.
    return 146.1*(stretch**2+2/stretch-3)-95.1*(stretch-1)


def calculate():
    geometry=json.loads((HERE/"../../archive_1818_1854/1828/results.json").read_text(encoding="utf8"))
    old_area=geometry["old_total_area"]
    seams=geometry["old_shape_face_areas"]
    active=[old_area-2*a for a in seams]
    exposed=[-2*a for a in seams]
    for chosen,whole,measured in zip(active,exposed,geometry["per_label_measured_six_area"],strict=True):
        assert abs(old_area+chosen-measured)<1e-8
        for load in (-0.41,0,0.12,0.5):
            common_offset=0.7*load**2+0.2
            assert abs((common_offset-load*chosen)-(common_offset-load*old_area-load*whole))<1e-11

    # Three independently measured spare geometries sharing an equilateral base of side 2.
    base=sqrt(3)
    heights=(1,3,5)
    areas=[base+3*sqrt(h*h+1/3) for h in heights]
    true_coverage=0.3
    parasite=1.2
    measured=[-2*base+true_coverage*area+parasite for area in areas]
    recovered=(measured[1]-measured[0])/(areas[1]-areas[0])
    heldout=measured[0]+recovered*(areas[2]-areas[0])
    assert abs(heldout-measured[2])<2e-12
    lever=(areas[2]-areas[0])/(areas[1]-areas[0])
    # Worst-case independent absolute bounds, not stochastic standard errors.
    read_error=0.02
    coverage_error=2*read_error/(areas[1]-areas[0])
    heldout_error=(abs(1-lever)+abs(lever))*read_error

    ratio=95.1/146.1
    sign_change=(-(1-ratio)+sqrt((1-ratio)**2+8))/2
    assert abs(rubber_response(sign_change))<1e-10
    return {"same_spare_area_offset_all_seams":old_area,
            "access_area_jumps":[round(x,8) for x in active],
            "all_material_jumps":[round(x,8) for x in exposed],
            "proposed_same_base_different_height":{
               "heights":heights,"areas":[round(x,8) for x in areas],
               "calibrated_force_areas":[round(x,8) for x in measured[:2]],
               "coverage":round(recovered,8),"coverage_error_if_each_area_force_error_0.02":round(coverage_error,8),
               "third_force_area_prediction":round(heldout,8),
               "worst_case_prediction_error_from_two_training_readings":round(heldout_error,8)},
            "silicone_measured_trace_fit":{
               "nontrivial_zero_stretch":round(sign_change,8),
               "fitted_mK_at_1.10_1.296_and_1.50":[round(rubber_response(x),6) for x in (1.1,1.296,1.5)],
               "separate_run_nearly_cancelled_reported_stretch":1.296}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    checking=cli.parse_args().check
    payload=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if checking or path.exists():
        if path.read_bytes()!=payload:
            raise ValueError("Mechanical contrast does not match the saved calculation")
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    print("2412 independent",hashlib.sha256(payload).hexdigest()[:12])
