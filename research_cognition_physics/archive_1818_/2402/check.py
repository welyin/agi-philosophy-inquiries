"""Two separately paid spherical null pulses from one inner station."""
import argparse
import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
D = Decimal


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=D, parse_int=D)


def f(radius, mass):
    return 1 - 2*mass/radius


def local_energy(radius, lower, upper):
    return 2*(upper-lower)/(f(radius,lower).sqrt()+f(radius,upper).sqrt())


def shell_mass(proper, radius):
    return proper - proper**2/(2*radius)


def inward_tortoise_distance(outer, inner, mass):
    return outer-inner + 2*mass*((outer-2*mass)/(inner-2*mass)).ln()


def flight_gap(radius, a, b, middle):
    return 2*f(a,middle).sqrt()*inward_tortoise_distance(b,radius,middle)


def intersection_radius(gap, a, b, middle):
    assert 0 < gap < flight_gap(a,a,b,middle)
    lo, hi = a, b
    for _ in range(148):
        mid = (lo+hi)/2
        if flight_gap(mid,a,b,middle) > gap:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def close(left, right):
    assert abs(left-right) <= D("1e-38"), (left, right)


def format_numbers(value):
    if isinstance(value, D):
        return float(f"{value:.13g}")
    if isinstance(value, list):
        return [format_numbers(item) for item in value]
    if isinstance(value, dict):
        return {k:format_numbers(v) for k,v in value.items()}
    return value


def calculate():
    cfg = read_json(HERE/"inputs.json")
    old = read_json(HERE/cfg["paid_energy_source"])
    fixture = read_json(HERE/cfg["station_geometry"])
    resolution = read_json(HERE/cfg["old_calorimeter_resolution"])["calorimeter_absolute_error_length"]
    e = old["active_payment"]["inner_local"]
    a,b = (fixture["radii"][name] for name in ("inner","outer"))
    mu = fixture["new_static_fixture"]["inner_proper_mass_length_base"]
    adm = fixture["new_static_fixture"]["total_ADM_mass_length"]
    assert cfg["paid_quanta_emitted"] == 2 and b > a > 2*adm
    low, past, high = [shell_mass(mu+k*e,a) for k in (0,1,2)]
    incoming, outgoing = high-past, past-low
    close(local_energy(a,low,past), e)
    close(local_energy(a,past,high), e)
    cases = []
    for gap in cfg["proper_launch_gaps"]:
        r = intersection_radius(gap,a,b,past)
        close(flight_gap(r,a,b,past),gap)
        transfer = 2*incoming*outgoing/(r-2*past)
        future = low+incoming+transfer
        assert low < future < high < b/2
        close(f(r,past)*f(r,future), f(r,low)*f(r,high))
        got_inner = local_energy(a,low,future)
        got_outer = local_energy(b,future,high)
        close(low+got_inner*f(a,low).sqrt()-got_inner**2/(2*a),future)
        close(high-got_outer*f(b,high).sqrt()-got_outer**2/(2*b),future)
        # Entire final apparatus from the two shell junctions, including binding.
        inner_final = mu + got_inner
        outer_initial = b*(f(b,high).sqrt()-f(b,adm).sqrt())
        outer_final = outer_initial+got_outer
        close(shell_mass(inner_final,a), future)
        close(future+outer_final*f(b,future).sqrt()-outer_final**2/(2*b),adm)
        coef = f(r,high).sqrt()/f(r,past).sqrt()
        close(local_energy(r,future,high), coef*local_energy(r,low,past))
        cases.append({"launch_gap":gap,"crossing_radius":r,"transfer_to_inward_mass_jump":transfer,
                      "future_gap_mass":future,"inward_after":future-low,"outward_after":high-future,
                      "inner_received_local":got_inner,"outer_received_local":got_outer,
                      "inner_change_relative_additive_model":got_inner-local_energy(a,low,low+incoming),
                      "outer_change_relative_additive_model":got_outer-local_energy(b,low+incoming,high),
                      "radial_tide_per_separation_at_vertex_future":2*future/r**3,
                      "radial_tide_per_separation_at_vertex_past":2*past/r**3})
    r = cfg["optimal_split_design_radius"]
    total = high-low
    base = r-2*low
    optimal_outgoing = total / (1+(1-2*total/base).sqrt())
    optimal_mid = low+optimal_outgoing
    optimal_gain = 2*optimal_outgoing**2/base
    close(2*optimal_outgoing*(total-optimal_outgoing)/(r-2*optimal_mid),optimal_gain)
    close(low+total-optimal_outgoing+optimal_gain,optimal_mid)
    for j in range(401):
        part = total*j/400
        assert 2*part*(total-part)/(r-2*low-2*part) <= optimal_gain + D("1e-40")
    return format_numbers({"successful_paid_quanta":2,"old_single_local_quantum":e,
        "mass_regions":{"inner":low,"past_middle":past,"outer_gap":high,"outside_station_ADM":adm},
        "before":{"first_reflected_inward":incoming,"second_outward":outgoing,
                  "proper_reflection_energy_each_direction":local_energy(b,past,high)},
        "largest_permitted_proper_gap_for_interior_crossing":flight_gap(a,a,b,past),
        "cases":cases,"old_single_calorimeter_resolution":resolution,
        "optimal_divisible_two_pulse_comparison":{"radius":r,"optimal_second_mass_fraction":optimal_outgoing/total,
            "future_and_past_middle_mass":optimal_mid,"maximum_transfer":optimal_gain,
            "two_equal_local_quanta_transfer":2*incoming*outgoing/(r-2*past),
            "proper_second_energy_at_optimum":local_energy(a,low,optimal_mid),
            "available_equal_whole_proper_quantum":e}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    with localcontext() as ctx:
        ctx.prec = 58
        result = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check or path.exists():
        if path.read_bytes() != result:
            raise SystemExit("2402 result mismatch")
    else:
        with path.open("xb") as handle:
            handle.write(result)
    print("2402",hashlib.sha256(result).hexdigest()[:12])
