"""Static transverse response of an actual 100-port half-filled relay."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "inputs.json").read_text("utf8"))


def positive_frequencies(order):
    pts, weights = np.polynomial.legendre.leggauss(order)
    t = (1 + pts) / 2
    scale = P["frequency_scale"]
    return zip(scale * t / (1 - t), weights * scale / (2 * np.pi * (1 - t)**2))


def relay(omega, gap):
    if math.isinf(gap):
        return 1., 0.
    return gap**2 / (gap**2 + omega**2), gap / (gap**2 + omega**2)


def green(sx, cx, sy, cy, sz, cz, omega, mass, gap, derivative=False):
    a, b = relay(omega, gap)
    w = 3 - cx - cy - cz
    z, mw = 1 + b*w, mass + a*w
    den = (omega*z)**2 + sx**2 + sy**2 + sz**2 + mw**2
    g = tuple(-entry/den for entry in (1j*omega*z, sx, sy, sz, mw))
    if not derivative:
        return g
    dden = 2*sx*(omega**2*z*b + cx + mw*a)
    gp = tuple(-(entry + dden*c)/den
               for entry, c in zip((1j*omega*b*sx, cx, 0, 0, a*sx), g))
    return g, gp


def vertex_trace(left, right, v0, vy, vm):
    """One quarter of Tr[left V right V] for V=v0+vy Γy+vm Γ4."""
    al = left[2]*vy + left[4]*vm
    ar = right[2]*vy + right[4]*vm
    dot = sum(a*b for a, b in zip(left[1:], right[1:]))
    vn = vy**2 + vm**2
    return ((v0**2 + vn)*left[0]*right[0] + 2*v0*(left[0]*ar + right[0]*al)
            + (v0**2 - vn)*dot + 2*al*ar)


def cross_trace(left, right, v0, vy, vm, u0, um):
    """Tr[(left W right - right W left)V]/4, W=(u0+um Γ4)ΓxΓy."""
    def wedge(i, j):
        return left[i]*right[j] - left[j]*right[i]
    return 2*((vm*um-v0*u0)*wedge(2, 1) + vy*u0*wedge(1, 0)
              - vy*um*wedge(4, 1))


def minus_double_w(left, right, u0, um):
    # ΓxΓy changes signs of the x,y vector components on conjugation.
    reflected = (right[0], -right[1], -right[2], right[3], right[4])
    return vertex_trace(left, reflected, u0, 0., um)


def soft(mass, gap, order, frequency_order):
    k = (np.arange(order//2)+.5)*2*np.pi/order
    sx, sy, sz = np.sin(k)[:,None,None], np.sin(k)[None,:,None], np.sin(k)[None,None,:]
    cx, cy, cz = np.cos(k)[:,None,None], np.cos(k)[None,:,None], np.cos(k)[None,None,:]
    total = np.zeros(3)
    for omega, weight in positive_frequencies(frequency_order):
        a, b = relay(omega, gap)
        g, gp = green(sx, cx, sy, cy, sz, cz, omega, mass, gap, True)
        v0, vm = -1j*omega*b*sy, a*sy
        u0, um = -1j*omega*b*cx*cy, a*cx*cy
        terms = (-2*vertex_trace(gp, gp, v0, cy, vm),
                 2*cross_trace(gp, g, v0, cy, vm, u0, um),
                 minus_double_w(g, g, u0, um))
        total += weight*np.array([np.mean(term.real) for term in terms])
    return total


def box(mass, gap, shape, frequency_order):
    """Raw finite periodic kernel: keep the box contact, including its twist."""
    x, y, z = np.meshgrid(*(np.arange(n)*2*np.pi/n for n in shape), indexing="ij")
    t = np.pi/shape[0]
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    kernel = np.zeros(3)
    for omega, weight in positive_frequencies(frequency_order):
        a, b = relay(omega, gap)
        gm = green(sx, cx, sy, cy, sz, cz, omega, mass, gap)
        gp = green(np.sin(x+2*t), np.cos(x+2*t), sy, cy, sz, cz, omega, mass, gap)
        v0, vm = -1j*omega*b*sy, a*sy
        u0 = -1j*omega*b*np.cos(x+t)*cy*np.sin(t)
        um = a*np.cos(x+t)*cy*np.sin(t)
        contact = gm[0]*(-1j*omega*b*cy) - gm[2]*sy + gm[4]*a*cy
        pieces = (contact + vertex_trace(gp, gm, v0, cy, vm),
                  cross_trace(gp, gm, v0, cy, vm, u0, um),
                  minus_double_w(gp, gm, u0, um))
        kernel += weight*np.array([np.mean(piece.real) for piece in pieces])/np.sin(t)**2
    return kernel


def bulk_wave(mass, gap, q, order, frequency_order):
    k = (np.arange(order//2)+.5)*2*np.pi/order
    x, y, z = k[:,None,None], k[None,:,None], k[None,None,:]
    sy, cy, sz, cz = np.sin(y), np.cos(y), np.sin(z), np.cos(z)
    t = q/2
    result = np.zeros(3)
    for omega, weight in positive_frequencies(frequency_order):
        a, b = relay(omega, gap)
        minus, center, plus = [green(np.sin(x+d), np.cos(x+d), sy, cy, sz, cz, omega, mass, gap)
                               for d in (-t, 0, t)]
        v0, vm = -1j*omega*b*sy, a*sy
        u0, um = -1j*omega*b*np.cos(x)*cy, a*np.cos(x)*cy
        parts = ((vertex_trace(plus, minus, v0, cy, vm)-vertex_trace(center, center, v0, cy, vm))
                 /np.sin(t)**2,
                 cross_trace(plus, minus, v0, cy, vm, u0, um)/np.sin(t),
                 minus_double_w(plus, minus, u0, um))
        result += weight*np.array([np.mean(p.real) for p in parts])
    return result


def archive(name):
    return json.loads((ROOT/P[name]).read_text("utf8"))


def original_electric():
    spec = importlib.util.spec_from_file_location("relay3497", ROOT/P["electric_implementation"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def common_fit(rows, routing):
    v, e, m = (np.array([r[routing][key] for r in rows]) for key in
               ("matter_squared", "electric", "magnetic"))
    rhs = v*e-m
    eb = (rhs[0]-rhs[-1])/(v[-1]-v[0])
    mb = rhs[0]+v[0]*eb
    return dict(bare_electric=eb, bare_magnetic=mb,
                total_electric=(eb+e).tolist(), total_magnetic=(mb+m).tolist(),
                middle_magnetic_residual=mb+m[1]-v[1]*(eb+e[1]))


def polynomial_range(coef, ends):
    lo, hi = ends
    candidates = [lo, hi]
    if abs(coef[2]) > 1e-14 and lo < -coef[1]/(2*coef[2]) < hi:
        candidates.append(-coef[1]/(2*coef[2]))
    values = [float(np.polynomial.polynomial.polyval(x, coef)) for x in candidates]
    return dict(minimum=min(values), maximum=max(values), extrema_tested_at=candidates)


def all_routing(rows):
    v = [r["tag"]["matter_squared"] for r in rows]
    rhs = [v_i*np.array(r["electric_polynomial"])-np.array(r["magnetic_polynomial"])
           for v_i, r in zip(v, rows)]
    eb = (rhs[0]-rhs[2])/(v[2]-v[0])
    residual = rhs[0] - rhs[1] + (v[0]-v[1])*eb
    window = P["routing_window"]
    # The three Lagrange polynomials at 0,.5,1 have sum of moduli <=7 on [-.5,1].
    toler = 7*P["absolute_readout_box"]
    bound_eb = toler*(2 + v[0] + v[2])/(v[2]-v[0])
    bound_res = 2*toler*(1 + v[1])
    assert polynomial_range(eb, window)["maximum"] + bound_eb < 0
    assert polynomial_range(residual, window)["maximum"] + bound_res < 0
    return dict(endpoint_electric_polynomial=eb.tolist(),
                endpoint_electric_range=polynomial_range(eb, window),
                middle_residual_polynomial=residual.tolist(),
                middle_residual_range=polynomial_range(residual, window),
                conditional_error_bounds=dict(endpoint_electric=bound_eb, middle_residual=bound_res))


def run():
    prior, instant = archive("electric_archive"), archive("instantaneous_archive")
    old = original_electric()
    old.P["routing"] = dict(tag=0, partial=.5, coherent=1)
    rows, boxes, limiting = {}, {}, {}
    for gap in P["detunings"]:
        rg = []
        for mass in P["masses"]:
            spatial = P["spatial_orders"]
            freq = P["frequency_orders"]
            base = soft(mass, gap, spatial[-1], freq[-1])
            coarser_omega = soft(mass, gap, spatial[0], freq[0])
            coarser_k = soft(mass, gap, spatial[0], freq[-1])
            sampled = [old.bulk(n, mass, gap, *(np.ones(3) for _ in range(3)), [1])
                       for n in P["electric_middle_orders"]]
            electric = [sampled[-1][f"y:{j}"]["electric"] for j in (0,1)]
            error_e = max(abs(sampled[0][f"y:{j}"]["electric"]-sampled[-1][f"y:{j}"]["electric"])
                          for j in (0,.5,1))
            if mass != .5:
                held = prior["bulk"][f"m{mass}:D{gap}:u0.0:power2"]
                assert max(abs(electric[j]-held[f"y:{j}"]["electric"]) for j in (0,1)) < 1e-8
            e2 = 2*(sum(electric)-2*sampled[-1]["y:0.5"]["electric"])
            epoly = [electric[0], electric[1]-electric[0]-e2, e2]
            sample = dict(mass=mass, magnetic_polynomial=base.tolist(),
                          electric_polynomial=epoly,
                          spatial_change=(base-coarser_k).tolist(),
                          frequency_change_at_coarse_k=(coarser_k-coarser_omega).tolist(),
                          electric_grid_change=error_e)
            speed = 1 + mass*gap/(gap+mass)
            for j, key in enumerate(("tag", "coherent")):
                magnetic = float(np.polynomial.polynomial.polyval(j, base))
                sample[key] = dict(matter_squared=speed, electric=electric[j], magnetic=magnetic,
                                   sea_ratio=magnetic/electric[j], matching_offset=speed*electric[j]-magnetic)
            rg.append(sample)
            if gap == P["box_detuning"] and mass != .5:
                raw = box(mass, gap, P["magnetic_box"], 80)
                for j in (0,1):
                    name = f"m{mass}:eta{j}"
                    pos = prior["real_space_stripe"][name]["extrapolated_M"]
                    val = np.polynomial.polynomial.polyval(j, raw)
                    boxes[name] = dict(virtual_frequency=val, occupied_spectrum=pos, difference=val-pos)
                    assert abs(val-pos) < 1.5e-7
                inf = soft(mass, math.inf, spatial[-1], freq[-1])
                expected = np.array(instant["samples"][str(mass)]["soft_M_polynomial"])
                limiting[str(mass)] = (inf-expected).tolist()
                assert np.max(abs(inf-expected)) < 8e-7
                sample["bulk_finite_stripes"] = {}
                for denom in P["bulk_stripe_denominators"]:
                    poly = bulk_wave(mass, gap, np.pi/denom, spatial[-1], freq[-1])
                    sample["bulk_finite_stripes"][str(denom)] = dict(tag=poly[0], coherent=sum(poly))
        rows[str(gap)] = dict(samples=rg, endpoint_fits={key:common_fit(rg, key)
                                                       for key in ("tag","coherent")},
                              all_common_routings=all_routing(rg))
    return dict(detunings=rows, finite_stripe=boxes, instantaneous_polynomial_errors=limiting)


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a,b))
    return math.isclose(a, b, abs_tol=2e-8, rel_tol=5e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = ROOT/"results.json"
    if args.check:
        assert close(result, json.loads(path.read_text("utf8"))), "3502 result mismatch"
        print("3502 finite-relay soft-magnetic check passed")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
