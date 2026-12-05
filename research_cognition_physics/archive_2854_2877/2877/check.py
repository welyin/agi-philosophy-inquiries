"""Exact transfer of a finite energy pulse between two massive surfaces."""
import argparse
import json
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 85
HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE / file).read_text(encoding="utf-8-sig"), parse_float=D)


def main():
    cfg = read("inputs.json")
    old = read(cfg["shell"])
    donor = D(old["shell_proper_energy_GeV"])
    receiver = D(cfg["receiver_initial_proper_energy_GeV"])
    r1 = D(old["station_areal_radius_m"])
    c = D(read(cfg["units"])["physical_light_speed_m_s"])
    hbar = D(read(cfg["units"])["hbar_GeV_s"])
    planck = D(read(cfg["planck"])["planck_energy_GeV"])
    ell = hbar * c / planck**2
    rc = D(read(cfg["core"])["example_schwarzschild_radius_m"])
    va = (1 - rc/r1).sqrt()
    vi = va - ell*donor/r1
    mu = r1*(1-vi**2)
    assert abs(mu-D(read(cfg["geometry"])["exterior_schwarzschild_radius_m"])) < D("1e-29")
    cargo = D(read(cfg["hot_cargo"])["physical_gap_GeV"])
    gate = read(cfg["gate"])
    tick = D(read(cfg["bank"])["unit"])
    tol = gate["gate_exchange_GeV"] * gate["absolute_detuning_upper_in_units_of_gate"]
    duration = D(cfg["mass_profile_duration_retarded_s"])
    mass_loss = cargo*(vi + ell*cargo/(2*r1))
    final_mu = mu - 2*ell*mass_loss
    max_mass_rate = D("1.5")*mass_loss/duration

    def destination(radius):
        v2 = (1-mu/radius).sqrt()
        w2 = (1-final_mu/radius).sqrt()
        exterior_lapse = v2 - ell*receiver/radius
        q2 = 2*mass_loss/(v2+w2)
        # Check exact outer-energy increment and unchanged outer ADM mass separately.
        assert abs(q2 - radius*(w2-v2)/ell) < D("1e-16")
        assert abs((w2-ell*(receiver+q2)/radius) - exterior_lapse) < D("1e-72")
        shortfall = cargo-q2
        n = (shortfall/tick).to_integral_value()
        outer_static = (1/(v2*exterior_lapse)-1)/4
        inner_static = (1/(vi*va)-1)/4
        outer_dynamic = max_mass_rate*radius/(2*c*receiver*v2**3)
        inner_dynamic = max_mass_rate*r1/(2*c*(donor-cargo)*vi**3)
        assert max(outer_static+outer_dynamic,inner_static+inner_dynamic)<1
        return {"radius_m":radius,"received_shortfall_GeV":shortfall,
                "nearest_tick_count":n,"absolute_residual_GeV":abs(shortfall-n*tick),
                "needed_receiver_p_over_sigma_abs_upper":outer_dynamic+outer_static,
                "needed_emitter_p_over_sigma_abs_upper":inner_dynamic+inner_static,
                "infinitesimal_Tolman_clock_ratio_minus_one":vi/v2-1,
                "finite_vs_test_pulse_GeV":q2-cargo*vi/v2}

    rows = {k:destination(r1+1000*v["common_baseline_km"]) for k,v in read(cfg["baselines"])["runs"].items()}
    target_ticks = D(cfg["design_ticks"])
    left,right = r1,D("1e5")
    for _ in range(165):
        mid = (left+right)/2
        if destination(mid)["received_shortfall_GeV"]<target_ticks*tick:
            left=mid
        else:
            right=mid
    center=(left+right)/2
    dx=D(cfg["test_position_radius_m"])
    tuned=destination(center)
    tuned["radius_error_m"]=dx
    tuned["worst_residual_at_radius_error_GeV"]=max(destination(center+dx)["absolute_residual_GeV"],
                                                    destination(center-dx)["absolute_residual_GeV"])
    assert all(v["absolute_residual_GeV"]>tol for v in rows.values())
    assert tuned["worst_residual_at_radius_error_GeV"]<tol
    return {"emitted_energy_GeV":cargo,"Killing_mass_loss_shortfall_from_emitted_GeV":cargo-mass_loss,
            "old_absolute_energy_tolerance_GeV":tol,"original_flights":rows,"designed_radius":tuned}


def encode(o):
    if isinstance(o,dict): return {k:encode(v) for k,v in o.items()}
    return str(+o) if isinstance(o,D) else o


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    out=encode(main())
    if opts.check:
        assert out==read("results.json")
    else:
        (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n","utf8")
    print("2877 mass balance, support and proper-energy landing PASS")

