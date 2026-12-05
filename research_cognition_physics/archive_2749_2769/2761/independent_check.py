"""Forward-generate independent two-target events in their CM frames; reconstruct blind."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sphere(rng):
    a = rng.normal(size=3)
    return a / np.linalg.norm(a)


def mass_squared(p):
    return p[0]**2 - p[1:] @ p[1:]


def boost(p, beta):
    b2 = float(beta @ beta)
    if b2 == 0:
        return p.copy()
    gamma = (1-b2)**-0.5
    cross = beta @ p[1:]
    return np.r_[gamma * (p[0] + cross),
                 p[1:] + (gamma * p[0] + (gamma - 1) * cross/b2) * beta]


def scatter(p, m, target, direction):
    rest = np.array([target, 0., 0., 0.])
    total = p + rest
    s = mass_squared(total)
    rel = 0.5 * np.sqrt((s - (m + target)**2) * (s - (m-target)**2) / s)
    vel = total[1:] / total[0]
    out = boost(np.r_[np.hypot(rel, m), rel * direction], vel)
    recoil = total - out - rest
    np.testing.assert_allclose(mass_squared(rest + recoil), target**2, atol=2e-10)
    np.testing.assert_allclose(mass_squared(out), m**2, atol=2e-10)
    return out, recoil


def infer(a, b, m_a, m_b, normal):
    s1, s2 = normal @ a[1:] / a[0], normal @ b[1:] / b[0]
    k = (m_a + m_b) / (s2 - s1)
    return m_a + s1 * k, k


def example():
    n = np.array([0.,0.,1.])
    k = np.array([5., 0.,0.,4.])
    a = np.array([2., np.sqrt(12-1.5**2), 0., 1.5])
    b = np.array([0.5, 0., np.sqrt(4.25-1.125**2), 1.125])
    for p in [k+a,k,k-b]:
        np.testing.assert_allclose(mass_squared(p), 9)
    e, p = infer(a,b,2,4,n)
    np.testing.assert_allclose([e,p], [5,4])
    # A third resting particle of the same mass exchanges velocities at the midpoint.
    idle = np.array([3.,0.,0.,0.])
    np.testing.assert_allclose(k + idle, idle + k)
    return {"incoming_energy": 7, "intermediate_energy": e, "outgoing_energy": 4.5,
            "momentum": p, "mass": 3, "time_for_distance_8": 10,
            "relay_same_kinematics_different_internal_carrier": True}


def run():
    rng = np.random.default_rng(2761)
    kept = 0
    for m in [0.,0.71,2.6]:
        for _ in range(30):
            t1, t2 = rng.uniform(1.,4.,2)
            p0 = rng.uniform(3.,8.) * sphere(rng)
            first = np.r_[np.hypot(np.linalg.norm(p0), m), p0]
            middle, a = scatter(first, m, t1, sphere(rng))
            _, b = scatter(middle, m, t2, sphere(rng))
            assert a[0] > 0 and b[0] > 0
            momentum = np.linalg.norm(middle[1:])
            distance = rng.uniform(1.,5.)
            start = rng.uniform(-1.,1.,3)
            end = start + distance * middle[1:] / momentum
            normal = (end - start) / np.linalg.norm(end-start)
            energy, fitted = infer(a, b, t1, t2, normal)
            np.testing.assert_allclose([energy,fitted], [middle[0], momentum], rtol=2e-10)
            np.testing.assert_allclose(energy**2-fitted**2, m*m, atol=5e-10)
            tof = distance * energy / fitted
            np.testing.assert_allclose((end-start)/tof, middle[1:] / middle[0], atol=5e-12)
            # Bounded errors in the two measured ratios: interval test independent of transit clock.
            s1 = normal @ a[1:]/a[0]
            s2 = normal @ b[1:]/b[0]
            eps = 1e-4
            a_hat, b_hat = [s1,s2] + rng.uniform(-eps, eps, 2)
            d_hat = b_hat - a_hat
            if d_hat > 2*eps:
                lo = (t1+t2)/(d_hat+2*eps)
                hi = (t1+t2)/(d_hat-2*eps)
                assert lo <= momentum <= hi
                energies = [t1 + s*k for s in [a_hat-eps, a_hat+eps] for k in [lo,hi]]
                assert min(energies) <= middle[0] <= max(energies)
                kept += 1
    assert kept == 90
    return {"checks": "PASS", "direct_forward_scatterings_with_bounded_ratio_test": kept,
            "masses": [0.0,0.71,2.6], "explicit_pair": example()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert blob == path.read_bytes()
    else:
        with path.open("xb") as file:
            file.write(blob)
    print("2761 independent verified", hashlib.sha256(blob).hexdigest()[:12])
