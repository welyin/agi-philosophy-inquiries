"""Real two-site alternate impulse histories, including hidden population correlations."""
import argparse
import cmath
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Q = 0.7
IMPULSE = math.sqrt(3)
EPS = (1 - Q) * (1 - Q**2) * Q**5
# Coefficients of (z-1)(w-1)(w-z²); rows (n_fastest-not-assumed, m, sign).
S = {(1, 2): 1, (3, 1): -1, (1, 1): -1, (3, 0): 1,
     (0, 2): -1, (2, 1): 1, (0, 1): 1, (2, 0): -1}


def gibbs(n, m):
    return (1 - Q) * (1 - Q**2) * Q**(n+2*m)


def laguerre(x, count):
    values = [1.0, 1-x]
    for n in range(2, count):
        values.append(((2*n-1-x)*values[-1] - (n-1)*values[-2])/n)
    return values


def sinc(x):
    return math.sin(x)/x if x else 1.


def port(delay, width=0., direct=False):
    # Each alternative delivers the same area at its own site, rectangular in time.
    u, v = sinc(width/2), sinc(width)
    x = IMPULSE**2/2 * (1 - math.cos(delay)) * u*u
    y = IMPULSE**2/4 * (1 + math.cos(2*delay)) * v*v
    phase = -IMPULSE**2/4 * (math.sin(delay)*u*u - math.sin(2*delay)*v*v/2)
    baseline = math.exp(-0.5*((1+Q)/(1-Q)*x + (1+Q**2)/(1-Q**2)*y))
    a, b = laguerre(x, 4), laguerre(y, 3)
    factor = math.exp(-(x+y)/2)
    delta = EPS * factor * sum(sign*a[n]*b[m] for (n,m),sign in S.items())
    if direct:
        a, b = laguerre(x, 128), laguerre(y, 64)
        for direction in (1, -1):
            test = factor * math.fsum((gibbs(n,m)+direction*EPS*S.get((n,m),0))*an*bm
                                       for n,an in enumerate(a) for m,bm in enumerate(b))
            assert abs(test - (baseline + direction*delta)) < 8e-14
    return baseline, delta, phase


def compensated_window(center, halfwidth, pulse_width, steps):
    reference = port(center, pulse_width)[2]
    result = [0., 0., 0.]
    for j in range(steps):
        t = center + halfwidth*((2*j+1)/steps-1)
        g, d, phase = port(t, pulse_width)
        for idx, signed in enumerate((g+d, g, g-d)):
            result[idx] += signed*cmath.exp(1j*(phase-reference)).real/steps
    return result


def tidy(item):
    if isinstance(item, dict):
        return {k: tidy(v) for k,v in item.items()}
    if isinstance(item, list):
        return [tidy(x) for x in item]
    return float(f"{item:.11g}") if isinstance(item, float) else item


def run():
    for selector in (lambda n,m:n, lambda n,m:m, lambda n,m:n+2*m):
        groups = {}
        for state, coeff in S.items():
            key = selector(*state)
            groups[key] = groups.get(key,0) + coeff
        assert all(x == 0 for x in groups.values())
    for a,b in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
        assert sum(s*n**a*m**b for (n,m),s in S.items()) == 0
    assert sum(n*(n-1)*m*s for (n,m),s in S.items()) == -4
    assert sum(n*m*(m-1)*s for (n,m),s in S.items()) == 2
    costs = {}
    for sign in (1,-1):
        rel_entropy = 0.
        for (n,m), coefficient in S.items():
            base = gibbs(n,m)
            p = base + sign * EPS * coefficient
            assert p >= 0
            if p:
                rel_entropy += p*math.log(p/base)
        costs[str(sign)] = rel_entropy
    points = []
    for fraction in (0., 1/3, 1/2, 2/3, 5/6, 1.):
        t = fraction*math.pi
        g, d, ph = port(t, direct=True)
        points.append({"delay_over_pi":fraction, "retarded_other_site":(math.sin(t)-math.sin(2*t)/2)/2,
                       "known_weyl_phase":ph,"signed_contrast_plus":g+d,
                       "signed_contrast_Gibbs":g,"signed_contrast_minus":g-d})
    center, half, width = 5*math.pi/6, math.pi/24, 0.2
    window = compensated_window(center, half, width, 2048)
    fine = compensated_window(center, half, width, 4096)
    assert max(abs(x-y) for x,y in zip(window,fine)) < 1e-9
    diff = (fine[0]-fine[2])/2
    # Hoeffding for one specified preparation with a fixed midpoint decision, no drift.
    trials = math.ceil(2*math.log(100)/diff**2)
    return tidy({"q_slow":Q,"q_fast":Q**2,"epsilon":EPS,
                 "joint_number_probability_n1_m2_plus_Gibbs_minus":[2*EPS,EPS,0.],
                 "relative_entropy_to_Gibbs_nats":costs,"impulse":IMPULSE,
                 "delta_impulses":points,"rectangular_pulse_width":width,
                 "uniform_delay_window_center_over_pi":5/6,
                 "uniform_delay_window_halfwidth_over_pi":1/24,
                 "window_fixed_phase_signed_contrasts_plus_Gibbs_minus":fine,
                 "bright_eligible_fractions_plus_Gibbs_minus":[(1+c)/2 for c in fine],
                 "bright_fraction_difference_plus_minus":diff,
                 "trials_for_known_two_simple_models_Hoeffding_error_le_0p01":trials})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    out = ROOT / "independent_results.json"
    current = run()
    if args.check:
        if json.loads(out.read_text(encoding="utf-8")) != current:
            raise SystemExit("3263 independent values differ")
        print("3263 independent verification passed")
    else:
        out.write_text(json.dumps(current,indent=2)+"\n",encoding="utf-8")
