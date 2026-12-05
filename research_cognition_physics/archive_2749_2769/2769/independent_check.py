"""Full four-dimensional Ricci, dust conservation and finite clock/heat accounts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def general(x):
    u, r = x[:2]
    psi = .10*np.sin(.63*u)+.0012*r*r+.02*np.cos(.24*r)*np.sin(u)
    chi = 1-2*(.9-.05*u+.004*np.sin(2*u))/r+.012*np.sin(.2*r)*np.cos(.7*u)
    return psi, chi


def vaidy(x):
    u, r = x[:2]
    return 0*u, 1-2*(1.4-.06*u-.03*u*u)/r


def metric(x, fields):
    u, r, theta, phi = x
    psi, chi = fields(x)
    g = np.diag(np.array([-np.exp(2*psi)*chi, 0., r*r, r*r*np.sin(theta)**2]))
    g[0, 1] = g[1, 0] = -np.exp(psi)
    return g


def first(fun, x):
    return np.stack([np.asarray(fun(x + 1j*1e-20*v)).imag / 1e-20 for v in np.eye(4)])


def gamma(x, fields):
    g = metric(x, fields)
    dg = first(lambda y: metric(y, fields), x)
    low = np.empty((4, 4, 4))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                low[a, b, c] = (dg[b, a, c]+dg[c, a, b]-dg[a, b, c])/2
    return np.einsum("ad,dbc->abc", np.linalg.inv(g), low)


def ricci(x, fields):
    h = 3e-5
    g = gamma(x, fields)
    d = np.stack([(gamma(x+h*v, fields)-gamma(x-h*v, fields))/(2*h) for v in np.eye(4)])
    return (np.einsum("aabd->bd", d) - np.einsum("daba->bd", d) +
            np.einsum("aae,ebd->bd", g, g) - np.einsum("ade,eba->bd", g, g))


def dust(x, fields):
    density = (.06+.06*x[0])/(4*np.pi*x[1]**2)
    cov = np.diag([density, 0., 0., 0.])
    inverse = np.linalg.inv(metric(x, fields))
    return inverse @ cov @ inverse


def run():
    curvature_defects = []
    conservation_defects = []
    for u in [.2, .6, 1.3]:
        for r in [4.5, 7., 11.]:
            x = np.array([u, r, 1.18, .31])
            for fields in [general, vaidy]:
                psi, chi = fields(x)
                deriv = first(fields, x)
                ell = np.array([0, 1., 0, 0])
                n = np.array([2*np.exp(-psi), -chi, 0, 0])
                geom = ricci(x, fields)
                g = metric(x, fields)
                assert abs(ell@g@n+2) < 1e-12 and abs(n@g@n) < 1e-12
                expected = 2*deriv[1, 0]/r
                curvature_defects += [abs(ell@geom@ell-expected),
                                      abs(n@geom@n - 4*np.exp(-psi)*deriv[0, 1]/r - chi**2*expected)]
                stress = dust(x, fields)
                ch = gamma(x, fields)
                divergence = (np.einsum("aab->b", first(lambda y: dust(y, fields), x)) +
                              np.einsum("aac,cb->b", ch, stress) +
                              np.einsum("bac,ac->b", ch, stress))
                conservation_defects.append(np.linalg.norm(divergence))
                if fields is vaidy:
                    cov = g @ stress @ g
                    curvature_defects.extend(abs(z) for z in (ell@(geom-8*np.pi*cov)@ell,
                                                               n@(geom-8*np.pi*cov)@n))
    assert max(curvature_defects) < 2e-8 and max(conservation_defects) < 1e-10
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (nodes+1)/2
    w = weights/2
    luminosity = .06 + .06*t
    measured = []
    contraction_errors = []
    for radius in [4.5, 11.]:
        powers, durations = [], []
        for u, lum in zip(t, luminosity):
            loc = np.array([u, radius, .9, -.2])
            _, chi = vaidy(loc)
            observer = np.array([1/np.sqrt(chi), 0, 0, 0])
            outward = np.array([-1/np.sqrt(chi), np.sqrt(chi), 0, 0])
            g = metric(loc, vaidy)
            assert abs(observer@g@observer+1) < 1e-12 and abs(outward@g@outward-1) < 1e-12
            cov = g @ dust(loc, vaidy) @ g
            power = -4*np.pi*radius**2*(observer@cov@outward)
            powers.append(power)
            durations.append(np.sqrt(chi))
            contraction_errors.append(abs(power*chi - lum))
        durations = np.array(durations)
        local_energy = float(w @ (durations*np.array(powers)))
        normalized = float(w @ (durations**2*np.array(powers)))
        measured.append([round(local_energy, 10), round(normalized, 10)])
    assert max(contraction_errors) < 1e-12
    assert measured[0][0] > measured[1][0] > .09
    assert measured[0][1] == measured[1][1] == .09
    old = json.loads((Path(__file__).resolve().parent.parent / "../archive_1855_1892/1860" / "results.json").read_text(encoding="utf8"))
    audit = {}
    for label, history in old["histories"].items():
        stored_mass = history["mass_at_marker"]
        inner_chi = 1-2*stored_mass/10
        for named, radius in [("middle", 15), ("outer", 30)]:
            clock_sq = (1-2*stored_mass/radius)/inner_chi
            prediction = history["source_power_at_marker"]/clock_sq
            assert abs(clock_sq-history[named+"_K_squared"]) < 1e-11
            assert abs(prediction-history["receiver_power_at_marker"][named]) < 2e-14
        audit[label] = round(float(history["source_power_at_marker"]/clock_sq), 13)
    assert old["active_payment"]["ADM_outside"] == .4
    return {"round": 2769, "1860_outer_powers_by_original_history": audit,
            "1860_global_exterior_ADM_constant": .4, "general_and_vaidya_four_dimensional_points": 18,
            "full_ricci_projection_error_below": 2e-8,
            "raised_stress_divergence_below": 1e-10,
            "station_local_and_normalized_energies": measured, "boundary_energy_loss": .09}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
    print("2769 independent", hashlib.sha256(raw).hexdigest()[:12])
