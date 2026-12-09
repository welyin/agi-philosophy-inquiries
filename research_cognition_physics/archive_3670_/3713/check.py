"""Reproduce the composition-transfer calculation; Python standard library only."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def endpoints(center_width, n=1):
    center, width = center_width
    return [center - n * width, center + n * width]


def hull(xs):
    values = list(xs)
    return [min(values), max(values)]


def pair_interval(operation, a, b):
    return hull(operation(x, y) for x, y in itertools.product(a, b))


def add(a, b):
    return [a[0] + b[0], a[1] + b[1]]


def sub(a, b):
    return [a[0] - b[1], a[1] - b[0]]


def mul(a, b):
    return pair_interval(lambda x, y: x*y, a, b)


def div(a, b):
    assert b[0]*b[1] > 0
    return pair_interval(lambda x, y: x/y, a, b)


def point(value):
    return [value, value]


def run(data):
    obs = data["observables"]
    elem = data["elements_Z_mass"]
    p = {name: z/m for name, (z, m) in elem.items()}
    for name, fractions in data["alloy_mass_fractions"].items():
        p[name] = sum(p[element]*fraction for element, fraction in fractions.items())
    bodies = data["torsion_p"]
    src = data["source_p_B_per_mu"]
    core, mantle = src["core"], src["mantle"]
    nominal_core, core_lo, core_hi = data["core_fraction_nominal_and_range"]
    earth = [nominal_core*x + (1-nominal_core)*y for x, y in zip(core, mantle)]
    sun = src["sun"]
    earth_eta = [obs["earth_ti_pt"][0], math.hypot(*obs["earth_ti_pt"][1:])]
    p1, p2 = p["TiAlloy"], p["PtAlloy"]
    pb, pt, pa = (bodies[name] for name in ("Be", "Ti", "Al"))
    pk, pc, pw = (p[name] for name in ("K39", "Cs133", "W"))

    def transfer(e, s, pe, ps):
        def slope(eta, a, b):
            return eta/(a-b - eta*((a+b)/2-pe))

        def predict(m, a, b):
            return m*(a-b)/(1+m*((a+b)/2-pe))

        b = slope(e, p1, p2)
        ms = slope(s, pb, pt)
        rw = (pw-pe)/(ps-pe)
        mw = (b*(1-rw)+rw*ms*(1+b*(ps-pe)))/(1+b*(pw-pe))
        return [predict(b, pb, pt), predict(ms, pb, pa), predict(mw, pk, pc)]

    def conservative_w(e, s, pe, ps):
        def slope(eta, a, b):
            return div(eta, sub(point(a-b), mul(eta, sub(point((a+b)/2), pe))))
        be = slope(e, p1, p2)
        ms = slope(s, pb, pt)
        dw, ds = sub(point(pw), pe), sub(ps, pe)
        r = div(dw, ds)
        num = add(mul(be, sub(point(1), r)), mul(mul(r, ms), add(point(1), mul(be, ds))))
        mw = div(num, add(point(1), mul(be, dw)))
        return div(mul(mw, point(pk-pc)), add(point(1), mul(mw, sub(point((pk+pc)/2), pe))))

    fixed_center = transfer(earth_eta[0], obs["sun_be_ti"][0], earth[0], sun[0])
    results = {"composition":{"earth":earth,"sun":sun,"W_p":pw,"alloy_Ti_p":p1,"alloy_Pt_p":p2},
               "central_E_BeTi_S_BeAl_W_KCs":fixed_center, "input_boxes":{}}
    for n in data["error_widths"]:
        e, s = endpoints(earth_eta, n), endpoints(obs["sun_be_ti"], n)
        samples = [transfer(x, y, earth[0], sun[0]) for x, y in itertools.product(e, s)]
        boxes = [hull(col) for col in zip(*samples)]
        pe = hull(mantle[0]+w*(core[0]-mantle[0]) for w in (core_lo,core_hi))
        source_varied = conservative_w(e, s, pe, data["sun_p_range"])
        measured = [endpoints(obs[key], n) for key in ("earth_be_ti","sun_be_al")]
        results["input_boxes"][str(n)] = {
            "fixed_source_eta_E_BeTi_S_BeAl_W_KCs":boxes,
            "comparison_data_E_BeTi_S_BeAl":measured,
            "overlap":[x[0]<=y[1] and y[0]<=x[1] for x,y in zip(boxes, measured)],
            "W_KCs_outer_with_composition_sensitivity":source_varied}

    k = 1000*(sun[1]-earth[1])/(sun[0]-earth[0])
    def charge(p_value, baryons):
        return 1000*(baryons-earth[1])-k*(p_value-earth[0])

    abund = data["W_isotope_fractions"]
    aw = sum(int(mass)*f for mass,f in abund.items())
    assert abs(sum(abund.values())-1)<1e-14
    lw = charge(pw, aw/elem["W"][1])
    lk, lc = charge(pk, 39/elem["K39"][1]), charge(pc, 133/elem["Cs133"][1])
    assert max(abs(charge(*obj)) for obj in (earth, sun))<1e-13
    cu, lead = (data["uranium_test_p_B_per_mu"][name] for name in ("Cu","PbAlloy"))
    delta_p, delta_B = cu[0]-lead[0],cu[1]-lead[1]
    sb, sn = data["uranium_long_range_S_B_and_N"]

    # Long-range inverse-square integrals of the assembled rotating source, mass row 1.
    rb = sb[0]/delta_B
    rn = sn[0]/(delta_B-delta_p)
    rp = rb-rn
    dcharge = 1000*delta_B-k*delta_p
    rotor = charge(rp, rb)
    # Include last-digit rounding of BOTH the Table XI test bodies and Table X sensitivities.
    dp, db = endpoints([delta_p,1e-7]),endpoints([delta_B,1e-7])
    rb_box = div(endpoints(sb), db)
    rn_box = div(endpoints(sn), sub(db,dp))
    # The same rb participates in both terms. Collect its coefficients first.
    rotor_box = add(add(mul(point(1000-k),rb_box), mul(point(k),rn_box)),
                    point(k*earth[0]-1000*earth[1]))
    dcharge_box = sub(mul(point(1000),db),mul(point(k),dp))
    tilt = data["uranium_rotor_multiplicative_tilt_range"]
    coeff_box = mul(mul(rotor_box,dcharge_box),tilt)
    ua = obs["uranium_cu_pb_delta_cm_s2"]
    ubox = [v/obs["uranium_common_cm_s2"] for v in endpoints(ua, 2)]
    third_box = mul(sub(db,mul(point(2),dp)),sub(mul(point(2),rn_box),rb_box))
    third_agrees = third_box[0] <= -0.0277 + .00005 and third_box[1] >= -0.0277 - .00005
    # With all three columns one linear form must obey 2 N = B + (N-Z).
    # Compare one pair at a time; their spread is a diagnostic, not an error model.
    dc = delta_B-2*delta_p
    rc = -0.0277/dc
    true_dc = sub(db,mul(point(2),dp))
    rc_box = div(endpoints([-.0277,.00005]),true_dc)
    pair_calibrations = {}
    for pair, rbc, rpc in [("B,N",rb,rb-rn),("B,N-Z",rb,(rb-rc)/2),
                           ("N,N-Z",2*rn-rc,rn-rc)]:
        L = charge(rpc,rbc)
        pair_calibrations[pair] = {"B":rbc,"Z":rpc,"L":L,"response_per_epsilon":L*dcharge}
    closure = sub(mul(point(2),rn_box),add(rb_box,rc_box))
    assert closure[0]*closure[1] > 0 and not third_agrees
    cases = {}
    for ep in data["blind_epsilon_examples"]:
        bounds = mul(point(ep),coeff_box)
        cases[str(ep)] = {
            "W_KCs":ep*lw*(lk-lc)/(1+ep*lw*(lk+lc)/2),
            "B_N_only_U_Delta_a_over_g_box":bounds,
            "required_L_eff_if_tilt_unity":div(ubox,point(ep*dcharge)),
            "B_N_only_fits_all_rounding_at_2widths":ubox[0]<=bounds[0] and bounds[1]<=ubox[1],
            "B_N_only_fails_all_rounding_at_2widths":bounds[1]<ubox[0] or ubox[1]<bounds[0]}
    results["two_coordinate"] = {"charge_slope":k,"charges_W_K_Cs":[lw,lk,lc],
        "B_N_Z_rotor_center":[rb,rn,rp],"rotor_charge_center":rotor,"rotor_charge_outer":rotor_box,
        "rotor_Cu_Pb_difference":dcharge,"coefficient_central_tilt_unity":rotor*dcharge,
        "U_coefficient_outer":coeff_box,"third_column_pred_outer":third_box, "triple_closes_with_rounding":third_agrees,
        "U_2width_observed_ratio":ubox,"examples":cases,
        "column_pair_diagnostics":pair_calibrations,"twoN_minus_B_minus_NminusZ_box":closure}
    assert all(all(row["overlap"]) for row in results["input_boxes"].values())
    assert cases[str(data["blind_epsilon_examples"][0])]["B_N_only_fits_all_rounding_at_2widths"]
    # The lattice value scales a possible same-geometry signal; it is a single-species measurement.
    signal_scale = 33.3
    published_error = math.hypot(5.6, 2.7)
    largest = max(abs(x) for x in results["input_boxes"]["2"]["W_KCs_outer_with_composition_sensitivity"])
    results["lattice_scale_comparison"] = {
        "Cs_single_species_field_nm_s2":signal_scale,
        "Cs_single_species_error_nm_s2":published_error,
        "two_width_composition_outer_abs_scaled_nm_s2":signal_scale*largest,
        "error_over_largest_scaled_signal":published_error/(signal_scale*largest)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    output = HERE/"results.json"
    if args.check:
        assert json.loads(output.read_text(encoding="utf-8-sig")) == result
        print("3713: verified")
    else:
        output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
