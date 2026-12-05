"""Verify the two-shell pulse from constant exterior mass and both junctions."""
import argparse
import json
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 90
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"), parse_float=D)


def run():
    spec = read("inputs.json")
    prop = read(spec["shell"])
    units = read(spec["units"])
    ell = units["hbar_GeV_s"] * units["physical_light_speed_m_s"] / read(spec["planck"])["planck_energy_GeV"]**2
    core = read(spec["core"])["example_schwarzschild_radius_m"] / (2*ell)
    initial1 = D(prop["shell_proper_energy_GeV"])
    initial2 = D(spec["receiver_initial_proper_energy_GeV"])
    r1 = D(prop["station_areal_radius_m"])
    q = read(spec["hot_cargo"])["physical_gap_GeV"]
    tick = read(spec["bank"])["unit"]
    gate = read(spec["gate"])
    tolerance = gate["gate_exchange_GeV"] * gate["absolute_detuning_upper_in_units_of_gate"]
    du = D(units["physical_light_speed_m_s"]) * D(spec["mass_profile_duration_retarded_s"])

    def lapse(mass, radius):
        return (1-2*ell*mass/radius).sqrt()

    def exterior(interior_mass, radius, proper):
        return interior_mass + proper*lapse(interior_mass, radius) - ell*proper**2/(2*radius)

    mi = exterior(core, r1, initial1)
    mf = exterior(core, r1, initial1-q)
    d = mi-mf
    assert d > 0

    def local2(radius):
        total = exterior(mi, radius, initial2)
        # Both times have the same exterior mass, independent of total proper mass gained.
        new_proper = radius/ell*(lapse(mf,radius)-lapse(total,radius))
        assert abs(exterior(mf,radius,new_proper)-total) < D("1e-22")
        return new_proper-initial2

    def target_radius(loss):
        # The radius-loss function is monotonic. Bracket each band edge.
        lo, hi = r1, 10000*r1
        assert q-local2(lo) < loss < q-local2(hi)
        for _ in range(155):
            mid = (lo+hi)/2
            if q-local2(mid) > loss: hi = mid
            else: lo = mid
        return (lo+hi)/2

    def sample(radius):
        total = exterior(mi, radius, initial2)
        pulse = local2(radius)
        deficit = q-pulse
        assert abs(2*d-pulse*(lapse(mi,radius)+lapse(mf,radius))) < D("1e-21")
        # Redshift test: vary actual shell rest energies at fixed radii.
        def adm(e1,e2):
            return exterior(exterior(core,r1,e1),radius,e2)
        slope1 = (adm(initial1+1,initial2)-adm(initial1-1,initial2))/2
        slope2 = (adm(initial1,initial2+1)-adm(initial1,initial2-1))/2
        ratio = slope1/slope2
        assert abs(ratio-lapse(mi,r1)/lapse(mi,radius)) < D("1e-42")
        # Support pressure: maximum absolute Vaidya derivative for cubic smoothstep.
        # Intermediate mass decreases; worst lapse before emission. Shell 1 loses inventory.
        peak = D("1.5")*d/du
        nearby = []
        for r, energy_min in ((r1,initial1-q),(radius,initial2)):
            nearby.append(r*peak/(2*energy_min*lapse(mi,r)**3))
        p_static_inner = (1/(lapse(core,r1)*lapse(mi,r1))-1)/4
        p_static_outer = (1/(lapse(mi,radius)*lapse(total,radius))-1)/4
        assert max(nearby)+max(p_static_inner,p_static_outer)<1
        counts = (deficit/tick).to_integral_value()
        return {
            "areal_radius_m":float(radius),
            "local_energy_loss_GeV":float(deficit),
            "nearest_integer_compensation":int(counts),
            "unabsorbed_absolute_detuning_GeV":float(abs(deficit-counts*tick)),
            "differential_redshift_deficit_fraction":float(1-ratio),
            "finite_minus_differential_loss_GeV":float(deficit-q*(1-ratio)),
            "junction_pressure_dynamic_ratio_upper_inner_outer":[float(x) for x in nearby],
        }

    runs = read(spec["baselines"])["runs"]
    baselines = {i: sample(r1+D(1000)*row["common_baseline_km"]) for i,row in runs.items()}
    loss = tick*spec["design_ticks"]
    center = target_radius(loss)
    band = [target_radius(loss-tolerance),target_radius(loss+tolerance)]
    err = D(spec["test_position_radius_m"])
    assert band[0] < center-err < center+err < band[1]
    return {
        "intermediate_killing_energy_deficit_GeV":float(q-d),
        "baseline_comparisons":baselines,
        "target_at_m":float(center),
        "radius_tolerance_band_m":[float(x) for x in band],
        "max_detuning_at_declared_radius_error_GeV":float(max(abs(q-local2(center+s*err)-loss) for s in [-1,1])),
        "matched_radius":sample(center),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    out=run()
    if args.check:
        assert out==json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("2877 independent shell discharge, Tolman derivative and support OK")

