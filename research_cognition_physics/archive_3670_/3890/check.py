"""Use the already balanced pulse. Never subtract SI clock numbers at float precision."""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
ONE = D(1)


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"), parse_float=D)


def response(change, baseline, left, right):
    """Squared clock-ratio factor for a signed INCREASE in a Schwarzschild radius."""
    return (ONE-change/(left-baseline)) / (ONE-change/(right-baseline))


def invert(factor, baseline, left, right):
    return (ONE-factor) / (ONE/(left-baseline) - factor/(right-baseline))


def summarize(c):
    pulse = read(c["source_pulse"])
    a = D(read(c["source_areal_radius"])["station_areal_radius_m"])
    u = D(read(c["initial_schwarzschild_radius"])["exterior_schwarzschild_radius_m"])
    units = read(c["unit_source"])
    light = D(units["physical_light_speed_m_s"])
    ell = D(units["hbar_GeV_s"]) * light / D(read(c["planck_source"])["planck_energy_GeV"])**2
    b = D(pulse["designed_radius"]["radius_m"])
    proper = D(pulse["emitted_energy_GeV"])
    delta = -2*ell*(proper-D(pulse["Killing_mass_loss_shortfall_from_emitted_GeV"]))
    # Both before and after the pulse the full exterior has the same mass.
    # Ratio factors use the original mass in each open vacuum segment.
    r1,r2 = D(c["clock_calibration_radius_m"]), D(c["clock_holdout_radius_m"])
    ticket = (proper - D(pulse["designed_radius"]["received_shortfall_GeV"]))
    vac = {}
    for r in (a,r1,r2):
        factor = response(delta,u,r,b)
        vac[str(r)] = {"clock_log_change":factor.ln()/2,
                       "radial_tidal_change_per_s2":light**2*delta/r**3}
    # The calibration is synthetic. It gives one signed mass increment, with
    # the physically registered baseline u and radii; the second clock is held out.
    recovered = invert(response(delta,u,r1,b),u,r1,b)
    pred2 = response(recovered,u,r2,b).ln()/2
    assert abs(recovered/delta-1)<D("1e-40")
    assert abs(pred2/vac[str(r2)]["clock_log_change"]-1)<D("1e-40")
    # Post-pulse setup with three preloaded, positive, fixed-radius banks.
    s1,s2,s3 = map(D,c["relay_areal_radii_m"])
    preload = -delta * D(c["relay_baseline_schwarzschild_step_over_pulse"])
    q = -delta * D(c["extra_inner_relay_step_over_pulse"])
    b1 = u+delta+preload
    b2 = b1+preload
    q2 = invert(1/response(q,b1,s1,s2),b2,s2,s3)
    changes = [q,q2-q,-q2]
    assert sum(changes)==0 and min(preload+x for x in changes)>0
    inside_factor = response(q,b1,s1,s2) * response(q2,b2,s2,s3)
    assert abs(inside_factor-1)<D("1e-85")
    residual = response(q2,b2,r2,s3).ln()/2
    # Proper masses and static junction pressures exist on both lists of relays.
    # Shell rests in Schwarzschild vacua with f± > 0 on both sides.
    def material_values(post):
        edges = [u+delta,b1,b2,b2+preload]
        if post:
            edges[1]+=q
            edges[2]+=q2
        masses=[]
        pressures=[]
        for r,uin,uout in zip((s1,s2,s3), edges, edges[1:]):
            vi=(1-uin/r).sqrt()
            vo=(1-uout/r).sqrt()
            masses.append((uout-uin)/(ell*(vi+vo)))
            pressures.append((1/(vi*vo)-1)/4)
        return masses,pressures
    old, oldp = material_values(False)
    new, newp = material_values(True)
    assert min(new+old)>0 and max(map(abs,oldp+newp))<1
    return {"emitted_local_J":proper*D(c["GeV_J"]),
            "outer_received_local_GeV":ticket,"delta_schwarzschild_radius_m":delta,
            "vacuum_shell_endpoint_clock_and_tide":vac,
            "clock2_inferred_log_change":pred2,
            "holdout_over_calibration_clock":pred2/vac[str(r1)]["clock_log_change"],
            "reference_clock_width_over_signal":D(c["clock_precision_example"])/abs(pred2),
            "outer_clock_and_external_tidal_change":0,
            "compensated_three_relay_candidate":{
                "enclosed_changes_at_two_intervals_over_release":[q/-delta,q2/-delta],
                "individual_relay_mass_steps_over_release":[x/-delta for x in changes],
                "inner_clock_ratio_identical":abs(inside_factor-1)<D("1e-85"),
                "outside_observables_identical":sum(changes)==0,
                "holdout_log_clock_difference_between_candidates":residual,
                "holdout_tidal_difference_per_s2":light**2*q2/r2**3,
                "proper_energy_change_of_relays_GeV":[y-x for x,y in zip(old,new)],
                "largest_pressure_over_surface_energy":max(map(abs,oldp+newp))}}


def encode(value):
    if isinstance(value,dict):
        return {k:encode(v) for k,v in value.items()}
    if isinstance(value,list):
        return [encode(v) for v in value]
    if isinstance(value,D):
        return format(value,".15g")
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with localcontext() as context:
        context.prec=95
        result=encode(summarize(read("inputs.json")))
    out=HERE/"results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf8"))
        print("3890 finite source, vacuum readback and exact compensated endpoints verified")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
