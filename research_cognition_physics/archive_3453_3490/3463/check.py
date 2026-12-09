"""Two fully occupied projected ports on a common pump and their static signals."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NODES, WEIGHTS = np.polynomial.legendre.leggauss(40)
UNIT = (1+NODES)/2
WG = WEIGHTS/2


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def f(k, theta):
    return 2*(np.cos(theta)*np.sin(k)-np.sin(theta)*np.sin(3*k))


def velocity(k, theta):
    return 2*(np.cos(theta)*np.cos(k)-3*np.sin(theta)*np.cos(3*k))


def coefficients(n):
    scale = np.sqrt(1+n*n)
    v0, v1 = 1/scale, n/scale
    return [n*v0, n*v1, n*(v1-v0)/np.sqrt(2)], [n*(v1+v0)/np.sqrt(2)]


def speed(n, sign):
    delta = (n-1)**2/(2*(1+n*n))
    return n*n*(1+sign*delta)


def stiffness(n, bond, pump):
    return 4*pump-bond*(2+0.5*(2*n/(1+n*n))**2)


def lapse(u, bond, pump):
    # Invert the exterior harmonic coordinate using the full two-gradient stiffness.
    n = 1-u
    z0 = stiffness(1, bond, pump)
    for _ in range(5):
        line = 1+(n-1)[..., None]*UNIT
        harmonic = (n-1)*np.sum(WG*np.sqrt(stiffness(line, bond, pump)/z0), axis=-1)
        n -= (harmonic+u)/np.sqrt(stiffness(n, bond, pump)/z0)
    return n


def roundtrip(cfg, theta, bond, pump):
    a = cfg["source_length"]
    inner, outer = [a*x for x in cfg["radii_over_source_length"]]
    c0 = velocity(0, theta)
    radius = inner+(outer-inner)*UNIT
    n = lapse(a/radius, bond, pump)
    emitter = float(lapse(np.array(a/inner), bond, pump))
    rows = []
    for kinf in cfg["asymptotic_wave_numbers"]:
        frequency = f(kinf, theta)
        times = []
        ranges = []
        for sign in (+1, -1):
            factor = speed(n, sign)
            k = frequency/(c0*factor)
            for _ in range(5):
                k -= (f(k, theta)-frequency/factor)/velocity(k, theta)
            vg = factor*velocity(k, theta)
            times.append(float(2*emitter*(outer-inner)*np.sum(WG/vg)))
            ranges.append([float(np.min(k)), float(np.max(k))])
        rows.append(dict(k_infinity=kinf, proper_rabi_clock_A=times[0], proper_rabi_clock_B=times[1],
                         clock_difference=times[1]-times[0],
                         relative_to_A=times[1]/times[0]-1, local_wave_number_ranges=ranges))
    lead = emitter*a*a*(1/inner-1/outer)/c0
    return dict(inner_clock=emitter, outer_clock=float(lapse(np.array(a/outer), bond, pump)),
                leading_difference_with_endpoint_clock=lead, rows=rows)


def full_energy(n, transverse, theta):
    length = len(n)
    ap = lambda size: 2*np.pi*(np.arange(size)+0.5)/size
    kz = ap(length)
    transform = np.exp(1j*np.outer(np.arange(length), kz))/np.sqrt(length)
    axial = (transform*f(kz, theta)) @ transform.conj().T
    px = f(ap(transverse), theta)
    values, counts = np.unique(np.round(np.hypot(px[:, None], px), 14), return_counts=True)
    total = 0.
    for endpoint in coefficients(n):
        gram = sum(np.outer(h, h) for h in endpoint)
        hop = axial*gram
        for p, count in zip(values, counts):
            diag = np.diag(p*np.diag(gram))
            eig = np.linalg.eigvalsh(np.block([[diag, hop], [hop, -diag]]))
            total -= count*np.sum(abs(eig))/2
    return total/(length*transverse**2)


def nonlinear_box(cfg, theta, pump):
    length = cfg["box_length"]
    pattern = np.cos(2*np.pi*np.arange(length)/length)
    h = cfg["box_amplitude"]
    out = []
    for n0 in cfg["background_clocks"]:
        base = full_energy(np.full(length, n0), length, theta)
        costs = []
        for sign in (-1, +1):
            n = n0+sign*h*pattern
            n *= n0/np.sqrt(np.mean(n*n))
            ec = full_energy(n, length, theta)-base
            costs.append(ec+2*pump*np.mean((n-np.roll(n, 1))**2))
        out.append(dict(N=n0, full_spectral_kernel=float(2*sum(costs)/h**2)))
    assert abs(out[0]["full_spectral_kernel"]-out[-1]["full_spectral_kernel"]) < 2e-6
    return out


def bend(e, sign, bond, pump):
    t = np.sin(np.pi*UNIT/2)
    x = t.copy()
    def index(p):
        n = lapse(e*p, bond, pump)
        c = speed(n, sign)
        delta = (n-1)**2/(2*(1+n*n))
        delta_n = (n*n-1)/(1+n*n)**2
        c_n = 2*n*(1+sign*delta)+sign*n*n*delta_n
        derivative = c_n*np.sqrt(stiffness(1, bond, pump)/stiffness(n, bond, pump))/c**2
        return 1/c, derivative
    for _ in range(7):
        eta, prime = index(x)
        x -= (x-t*eta)/(1-t*e*prime)
    eta, prime = index(x)
    return float(np.pi*np.sum(WG*e*x*prime/(eta-e*x*prime)))


def run(cfg):
    pre = read(HERE/cfg["original_band"])[-1]["root"]["angle"]
    original = read(HERE/cfg["pump"])
    one = original["integration"][-1]["massless_sea_gradient"]/2
    pump = original["pump_gradient"]
    routed = read(HERE/cfg["routed"])["integrals"][-1]
    bond = routed["first_bond"]+9*routed["third_bond"]
    assert abs(bond+4*one)<1e-12
    z0 = stiffness(1, bond, pump)
    assert abs(z0-4*routed["total"])<1e-12
    curves = []
    for sign in (1,-1):
        tests = []
        for u in cfg["source_over_impact"]:
            positive, negative = bend(u, sign, bond, pump), bend(-u, sign, bond, pump)
            even = (positive+negative)/(2*np.pi*u*u)
            assert abs(even-(5-sign*.25))<.005
            tests.append(dict(source_over_impact=u, positive=positive, even_over_pi=even))
        curves.append(dict(port="A" if sign==1 else "B", coefficient_over_pi=5-sign*.25,
                           finite_trajectory=tests))
    points = []
    for n in cfg["background_clocks"]:
        ports = coefficients(n+1.e-20j)
        derivative_norm = sum((h.imag/1.e-20)**2 for group in ports for h in group)
        z = float(stiffness(n, bond, pump))
        assert abs(4*pump-bond*derivative_norm-z)<1e-12
        points.append(dict(N=n, derivative_norm=float(derivative_norm), Z=z,
                           matched_reciprocal_Z=stiffness(1/n, bond, pump)))
    return dict(single_flavor_gradient=one, axial_bond_moment=bond,
                Z_at_one=z0, Z_prime_at_one=0, Z_second_at_one=bond, beta_stat=0.5,
                points=points, finite_box=nonlinear_box(cfg, pre, pump),
                bending=curves, echo=roundtrip(cfg, pre, bond, pump))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-8)
    return a==b


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking=parser.parse_args().check
    result=run(read(HERE/"inputs.json"))
    path=HERE/"results.json"
    if checking:
        assert close(result, read(path)), "results mismatch"
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("3463 OK")
