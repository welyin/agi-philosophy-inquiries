"""Reproduce the finite loaded-geometry echo and its monotone time enclosure."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
Q = PARAMS["proper_momentum_over_rest_energy"]
GAMMA = math.hypot(1.0, Q)
U = PARAMS["final_conformal_limit"]
DWELL = PARAMS["receiver_dwell_over_L"]
PANELS = 32768


def acceleration(a, k, fractions):
    dust, moving, _ = fractions
    return k * ((dust + moving / (GAMMA * math.hypot(1, Q/a)))/2 - a)


def source(a, fractions):
    dust, moving, light = fractions
    gamma = math.hypot(1, Q/a)
    density = dust/a**3 + moving*gamma/(GAMMA*a**3) + light/a**4
    pressure = moving*Q**2/(3*GAMMA*gamma*a**5) + light/(3*a**4)
    return density, pressure


def slopes(state, k, fractions):
    a, da = state[:2]
    energy = math.hypot(a, Q)
    return (da, acceleration(a, k, fractions), Q/energy, a*a/energy, a)


def scaled(state, step, slope):
    return tuple(x + step*y for x, y in zip(state, slope))


def nominal(k, fractions):
    h = U/PANELS
    state = (1., 0., 1., 0., 0.)
    arr = [state]
    residual = 0.
    for j in range(PANELS):
        first = slopes(state, k, fractions)
        second = slopes(scaled(state, h/2, first), k, fractions)
        third = slopes(scaled(state, h/2, second), k, fractions)
        fourth = slopes(scaled(state, h, third), k, fractions)
        full = tuple((x + 2*y + 2*z + w)/6
                     for x,y,z,w in zip(first,second,third,fourth))
        state = scaled(state, h, full)
        arr.append(state)
        if j % 100 == 0:
            a, da = state[:2]
            rho, _ = source(a, fractions)
            residual = max(residual, abs(da*da - k*(a**4*rho - a*a)))

    def at(t, field):
        index = min(PANELS-1, int(t/h))
        mix = t/h - index
        return (1-mix)*arr[index][field] + mix*arr[index+1][field]

    cross = root(lambda t: t-at(t,2))
    release = root(lambda t: at(t,3)-at(cross,3)-DWELL)
    back = release+at(release,2)
    assert back < U and residual < 5e-13
    return {"receiver_hit": cross, "receiver_clock_hit": at(cross,3),
            "receiver_release": release, "central_return": at(back,4),
            "conformal_return": back, "friedmann_max_residual": residual}


def root(fn):
    lo, hi = 0., U
    assert fn(lo) < 0 < fn(hi)
    for _ in range(53):
        mid = (lo+hi)/2
        if fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def enclosure(k, fractions):
    # On this window -a''/k lies between b0 and b1, by the dust+streams equation.
    dust, moving, _ = fractions
    amin = 1 - k*U**2/2
    if k == 0:
        return [6.,6.]
    b0 = amin - (dust+moving/GAMMA**2)/2
    b1 = 1 - (dust+moving/(GAMMA*math.hypot(1., Q/amin)))/2
    assert 0 < b0 <= b1 <= 1
    fine = 1024
    def integral(left, right, b, which, upper):
        if right < left:
            return -integral(right,left,b,which,not upper)
        width = (right-left)/fine
        increasing = which == "velocity"
        sh = 1 if upper == increasing else 0
        def response(i):
            t = left+(i+sh)*width
            a = 1-b*k*t*t/2
            if which == "velocity":
                return Q/math.hypot(a,Q)
            return a*a/math.hypot(a,Q)
        return math.fsum(response(i) for i in range(fine))*width

    # Functions increase at the respective physical roots. Reverse RHS for lower roots.
    hitlo = root(lambda t: t-1-integral(0,t,b0,"velocity",False))
    hithi = root(lambda t: t-1-integral(0,t,b1,"velocity",True))
    outlo = root(lambda t: integral(hitlo,t,b0,"clock",True)-DWELL)
    outhi = root(lambda t: integral(hithi,t,b1,"clock",False)-DWELL)
    retlo = outlo+1+integral(0,outlo,b0,"velocity",False)
    rethi = outhi+1+integral(0,outhi,b1,"velocity",True)
    return [retlo-b1*k*retlo**3/6-2e-11, rethi-b0*k*rethi**3/6+2e-11]


def solve():
    path = HERE.parent
    original = json.loads((path/"../archive_2777_2786/2779"/"inputs.json").read_text(encoding="utf8"))
    assert original["omega"] == PARAMS["clock_frequency"]
    assert original["observer_velocities"][0][0]/original["c0"] == Q/GAMMA
    results = {}
    fractions = PARAMS["source_energy_fractions"]
    assert abs(sum(fractions)-1)<1e-14
    L = PARAMS["initial_separation"]
    registered = PARAMS["terminal_record_error_over_L"] + 500*PARAMS["local_metric_tolerance"]
    for k in PARAMS["curvatures_times_L_squared"]:
        same = nominal(k, fractions)
        dust = nominal(k, [1,0,0])
        bounds = enclosure(k, fractions)
        rho = 3*(k/L**2)/PARAMS["geometrized_kappa"]
        volume = 2*math.pi**2/(k/L**2)**1.5 if k else None
        assert bounds[0]-1e-8 <= same["central_return"] <= bounds[1]+1e-8
        results[str(k)] = {"total_initial_density":rho, "total_initial_volume":volume,
                           "loaded":same, "dust_only":dust["central_return"],
                           "rigorous_loaded_return":bounds,
                           "with_hardware":[bounds[0]-registered, bounds[1]+registered]}
    kmax = str(PARAMS["curvatures_times_L_squared"][0])
    deadline = PARAMS["new_central_deadline_over_L"]
    assert results[kmax]["with_hardware"][1] < deadline < 6-registered
    assert results["0.00025"]["with_hardware"][0] > deadline
    old_tasks = json.loads((path/"../archive_2777_2786/2780"/"inputs.json").read_text(encoding="utf8"))
    old_data = json.loads((path/"../archive_2777_2786/2780"/"results.json").read_text(encoding="utf8"))
    old_slacks = [d-b["receiver_clock_at_commit"] for d,b in
                  zip(old_tasks["receiver_clock_deadlines"],old_data["branches"])]
    long_L = PARAMS["long_arm_separation"]
    fraction = PARAMS["loaded_apparatus_radius_over_L"]
    k = float(kmax)
    kappa = PARAMS["geometrized_kappa"]
    rho = 3*k/(kappa*long_L**2)
    # sin(z)^2 = z^2 - z^4/3 + O(z^6). Bound the exact sphere volume here.
    energy_upper = 4*math.pi*(fraction*long_L)**3*rho/3
    energy_lower = energy_upper*(1-k*fraction**2/5)
    gradient = (kappa/(8*math.pi))*PARAMS["local_apparatus_energy_budget"]/(fraction**2*long_L)
    max_cycles = math.ceil(PARAMS["clock_frequency"]*(U*long_L/original["c0"])/(2*math.pi))
    b_turn = 1-(fractions[0]+fractions[1]/GAMMA**2)/2
    return {"dimensionless_clock": "c0 times proper time / initial separation L",
            "weak_curvature_linear_coefficient": -(1183/48)*b_turn,
            "original_2780_flat_slacks": old_slacks,
            "long_arm": {"energy_in_ball_bounds": [energy_lower,energy_upper],
                         "weak_local_gradient_scale":gradient,
                         "finite_clock_turns_at_most":max_cycles,
                         "counter_bits":max_cycles.bit_length()},
            "flat_return": 6., "loaded_curvature_families":results,
            "hardware_time_radius":registered,
            "loaded_deadline_margin": deadline-results[kmax]["with_hardware"][1],
            "flat_deadline_margin": 6.-registered-deadline}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = solve()
    target = HERE / "results.json"
    if args.check:
        saved = json.loads(target.read_text(encoding="utf-8"))
        def same(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a, list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            if isinstance(a,(int,float)):
                return math.isclose(a,b,rel_tol=3e-10,abs_tol=2e-11)
            return a == b
        assert same(results,saved)
        print("2856: checks passed")
    else:
        target.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
