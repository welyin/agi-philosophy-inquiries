"""Check dimensions, an acoustic timing holdout, and the source-current nullspace."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def q(x):
    return F(str(x))


def balances(ep, es, ps):
    return (-ep-es, ep-ps, es+ps)


def analyze(cfg):
    data = cfg["Dy_2016"]
    length_nm = q(data["Dy_thickness_nm"])
    bp, bs = q(data["beta_phonon_kJ_per_cm3"]), q(data["beta_spin_kJ_per_cm3"])
    alpha_p, alpha_s = 1/bp, 1/bs
    contrast = alpha_p-alpha_s
    eps_pm = q(data["paramagnetic_calibration_strain"])
    heat = eps_pm*bp
    f = q(data["low_T_reported_spin_fraction_at_45ps"])
    spin = f*heat
    eps = alpha_p*heat-contrast*spin
    # The source's sign-cancellation and one honest partial acoustic holdout.
    cancel = alpha_p/contrast
    assert (1-cancel)*alpha_p+cancel*alpha_s==0
    timings = data["probe_width_times_approx_ps"]
    end = timings["onset"] + 2*(timings["maximum"]-timings["onset"])
    assert end == timings["return"]
    # E already holds the pump energy. p,s are excess populations above equilibrium.
    assert balances(1,-1,1)==(0,0,0)
    for numerator in range(101):
        moved=F(numerator,100)*spin
        ep,es,ps=heat-spin+moved,spin-moved,moved
        assert min(ep,es,ps)>=0 and balances(ep,es,ps)==(-heat,heat-spin,spin)
        # A common nonnegative release profile 6t(1-t), integrated from 0 to t.
        for t in (F(0),F(1,5),F(1,2),F(4,5),F(1)):
            released=3*t*t-2*t*t*t
            e0,p0,s0=(v*released for v in balances(ep,es,ps))
            assert min(heat+e0,p0,s0)>=0 and heat+e0+p0+s0==heat
            assert alpha_p*p0+alpha_s*s0 == released*eps
    unit_pm=1000*length_nm*contrast/1000  # 1 J/cm³ = 1/1000 kJ/cm³
    areal=heat*10**6*length_nm/F(10**7)  # kJ/cm³ -> mJ/cm³, nm -> cm
    assert spin == F(441,10000) and eps == -F(181,200000)
    return {
        "Dy_energy_scales_from_reported_central_coefficients": {
            "spin_fraction_for_zero_uniform_eigenstrain":cancel,
            "heat_from_250K_strain_J_per_cm3":1000*heat,
            "equivalent_80nm_Dy_areal_energy_mJ_per_cm2":areal,
            "fraction_of_incident_fluence_for_this_inferred_Dy_energy":areal/q(data["pump_fluence_mJ_per_cm2"]),
            "spin_load_at_reported_approx_fraction_J_per_cm3":spin*1000,
            "illustrative_two_reservoir_strain":eps,
            "illustrative_uniform_80nm_displacement_pm":eps*1000*length_nm,
            "illustrative_uniform_reciprocal_spacing_fractional_change":1/(1+eps)-1,
            "pure_phonon_to_spin_displacement_pm_per_J_per_cm3":-unit_pm,
            "pure_transfer_of_spin_load_would_change_length_pm":-unit_pm*(1000*spin),
            "current_identifiability_interval_J_per_cm3":[0,1000*spin],
            "difference_between_actual_endpoint_readings_in_counterexample_pm":0,
            "null_direction_EP_ES_PS":[1,-1,1],
            "free_inversion_density_gain_kJ_per_cm3_per_unit_strain":1/contrast
        },
        "Dy_timing_holdout": {
            "two_input_times_ps":[timings["onset"],timings["maximum"]],
            "predicted_near_return_ps":end,
            "reported_near_return_ps":timings["return"],
            "effective_front_speed_km_per_s_if_80nm_traversal":length_nm/(end-timings["onset"])
        }
    }


def printable(obj):
    if isinstance(obj,dict):
        return {k:printable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [printable(v) for v in obj]
    if isinstance(obj,F):
        return round(float(obj),12)
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    answer=printable(analyze(cfg))
    raw=(json.dumps(answer,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(dest.read_bytes())==answer,"Stored results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
