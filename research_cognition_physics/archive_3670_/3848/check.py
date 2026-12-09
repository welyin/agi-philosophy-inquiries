"""Transfer a frozen occupation pattern to a specified reciprocal force port."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def count_laws(n):
    """Integral weights for the uniform law and an equal-marginal preparation.

    Odd-indexed links form a matching. Given their occupations, available
    even-indexed links also form a matching. The correlated preparation replaces
    their independent fair coins by one shared fair coin.
    """
    assert n >= 2 and n % 2 == 0
    odd_links = list(range(1, n-1, 2))
    even_links = list(range(0, n-1, 2))
    uniform = [0] * (n//2 + 1)
    correlated_twice = [0] * len(uniform)
    for mask in range(1 << len(odd_links)):
        fixed = {edge for i, edge in enumerate(odd_links) if mask & (1 << i)}
        occupied = len(fixed)
        free = sum(e-1 not in fixed and e+1 not in fixed for e in even_links)
        for k in range(free + 1):
            uniform[occupied + k] += math.comb(free, k)
        correlated_twice[occupied] += (1 << free)
        correlated_twice[occupied + free] += (1 << free)
    assert uniform == [math.comb(n-d, d) for d in range(n//2+1)]
    assert sum(correlated_twice) == 2 * sum(uniform)
    return uniform, correlated_twice


def summarize(weights):
    mean = sum(d*w for d, w in enumerate(weights))/sum(weights)
    var = sum((d-mean)**2*w for d, w in enumerate(weights))/sum(weights)
    return mean, var


def check_microstates(n, k, amplitude, a):
    for mask in range(1 << (n-1)):
        if mask & (mask << 1):
            continue
        edges = [e for e in range(n-1) if mask & (1 << e)]
        coords = [2*j*a for j in range(n) if j not in edges and j-1 not in edges]
        coords += [a*(2*e+1) for e in edges for _ in range(2)]
        assert len(coords) == n
        full = [2*j*a for j in range(n)]
        assert abs((sum(x*x for x in coords)-sum(x*x for x in full))/a**2 + 2*len(edges)) < 1e-9
        for x in (a/2, -a/2, a/7):
            dx = a*0.00001
            def energy(shift):
                return sum(amplitude*math.cos(k*(pos-shift)) for pos in coords)
            gradient_force = (energy(x-dx)-energy(x+dx))/(2*dx)
            predicted = k*amplitude*math.sin(k*x)*(n-4*len(edges))
            assert abs(gradient_force-predicted) < k*amplitude*1e-7


def compute(config, data):
    n = config["matter_sites"]
    r = config["roi"]
    a = config["spacing_m"]
    k = math.pi/a
    amplitude = config["h"]*config["potential_hz"]
    force_per_atom = k*amplitude
    per_pair = 4*force_per_atom
    law, alt = count_laws(n)
    mean, variance = summarize(law)
    other_mean, other_var = summarize(alt)
    assert abs(mean-other_mean) < 1e-12
    z = [1, 1]
    for j in range(2, n+1):
        z.append(z[j-1]+z[j-2])
    pairs = sum(z[e]*z[f-e-2]*z[n-f-2] for e in range(0,n-1,2) for f in range(e+2,n-1,2))
    assert abs(other_var-variance - 2*pairs/z[n]) < 1e-12
    check_microstates(10, k, amplitude, a)

    # Signs are F(full preparation) - F(dilute preparation) at X = +a/2.
    _, density_f, err_f = data["full"][0]
    _, density_d, err_d = data["dilute"][0]
    unobserved = n-r
    def force_bounds(l1, u1, l2, u2):
        return [2*force_per_atom*(r*(l1-u2)-unobserved),
                2*force_per_atom*(r*(u1-l2)+unobserved)]
    central = force_bounds(density_f, density_f, density_d, density_d)
    wide = force_bounds(max(0,density_f-err_f), min(1,density_f+err_f),
                        max(0,density_d-err_d), min(1,density_d+err_d))
    # Bound on the source force for each changed pair, relative to full matter.
    atom_mass = config["atomic_mass_kg"]*config["rubidium87_mass_u"]
    body_mass = config["body_mass_cap_kg"]
    separation = config["min_separation_m"]
    grav_pair = 6*config["standard_gravity_constant"]*atom_mass*body_mass*a*a/separation**4
    return {"states": sum(law), "uniform_D_weights": law,
            "correlated_D_weights_twice": alt, "D_mean_both": mean,
            "D_var_uniform": variance, "D_var_equal_marginals": other_var,
            "pair_step_N": per_pair, "thermal_mean_force_N": force_per_atom*(n-4*mean),
            "thermal_mean_change_from_full_N": -per_pair*mean,
            "rms_force_fluctuation_N": per_pair*math.sqrt(variance),
            "equal_marginals_rms_force_fluctuation_N": per_pair*math.sqrt(other_var),
            "initial_roi_force_difference_central_N": central, "initial_one_width_box_N": wide,
            "thermal_change_in_sum_x2_m2": -2*a*a*mean,
            "newton_pair_bound_N": grav_pair, "newton_from_full_max_N": (n//2)*grav_pair,
            "newton_two_arbitrary_preps_max_N": n*grav_pair,
            "two_prep_newton_over_registered_floor": n*grav_pair/config["force_readout_floor_N"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = load("inputs.json")
    result = compute(cfg, load(cfg["source_data"]))
    if args.check:
        assert result == load("results.json")
        print("3848 force transfer, measured preparation bounds, thermal fluctuation and gravity ceiling verified")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
