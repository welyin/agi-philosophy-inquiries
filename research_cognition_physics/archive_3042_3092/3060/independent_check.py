"""Finite traction-free elastic shell and a compressible internal source, no fixed wall."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def radial_solution(nelements, a, outer, lam, mu, source_bulk, unloaded_pressure):
    """Minimize shell energy plus source energy with linear radial elements."""
    h = (outer-a)/nelements
    diag = [0.] * (nelements+1)
    off = [0.] * nelements
    rhs = [0.] * (nelements+1)
    rhs[0] = a*a*unloaded_pressure
    diag[0] = 3*source_bulk*a
    for j in range(nelements):
        for point in (-1/math.sqrt(3), 1/math.sqrt(3)):
            left, right = (1-point)/2, (1+point)/2
            r = a+(j+right)*h
            forms = [(-r/h, left), (r/h, right)]
            def stiffness(i, k):
                di, vi = forms[i]
                dk, vk = forms[k]
                return h/2*(lam*(di+2*vi)*(dk+2*vk) + 2*mu*(di*dk+2*vi*vk))
            diag[j] += stiffness(0, 0)
            off[j] += stiffness(0, 1)
            diag[j+1] += stiffness(1, 1)
    for j, cross in enumerate(off):
        factor = cross/diag[j]
        diag[j+1] -= factor*cross
        rhs[j+1] -= factor*rhs[j]
    values = [0.] * (nelements+1)
    values[-1] = rhs[-1]/diag[-1]
    for j in reversed(range(nelements)):
        values[j] = (rhs[j]-off[j]*values[j+1])/diag[j]
    strains = []
    for radius in (2*a, 4*a):
        j = round((radius-a)/h)
        assert abs(a+j*h-radius) < 1e-12
        radial = (values[j+1]-values[j-1])/(2*h)
        hoop = values[j]/radius
        strains.append((radial+2*hoop, radial-hoop))
    return values[0], unloaded_pressure-3*source_bulk*values[0]/a, strains


def run():
    a, outer, lam, mu, source_bulk, unloaded = 1., 7., 2., 3., 4., 0.0001
    bulk = lam+2*mu/3
    shell_ratio = a**3/(outer**3-a**3)
    radial_compliance = shell_ratio/(3*bulk) + (1+shell_ratio)/(4*mu)
    pressure = unloaded/(1+3*source_bulk*radial_compliance)
    displacement = a*pressure*radial_compliance
    trace = pressure*shell_ratio/bulk
    shear_coeff = pressure*(1+shell_ratio)*a**3/(4*mu)
    shell_energy = 2*math.pi*a*a*pressure*displacement
    source_volume_change = 4*math.pi*a*a*displacement
    bulk_volume = 4*math.pi*a**3/3
    source_energy_change = -unloaded*source_volume_change + source_bulk*source_volume_change**2/(2*bulk_volume)
    assert math.isclose(shell_energy+source_energy_change, -unloaded*source_volume_change/2, rel_tol=1e-12)
    rows = []
    for n in (96, 192, 384, 768):
        ua, p, strains = radial_solution(n, a, outer, lam, mu, source_bulk, unloaded)
        rows.append(dict(elements=n, surface_displacement=ua, effective_pressure=p,
                         near_trace=strains[0][0], far_trace=strains[1][0],
                         differential_trace=strains[0][0]-strains[1][0],
                         shear_near_far_ratio=strains[0][1]/strains[1][1]))
    for previous, current in zip(rows, rows[1:]):
        ratio = abs(previous["differential_trace"]/current["differential_trace"])
        assert 3.9 < ratio < 4.1
    assert abs(rows[-1]["effective_pressure"]/pressure-1) < 4e-5
    assert abs(rows[-1]["shear_near_far_ratio"]-8) < 0.002
    return dict(model_units=dict(a=a, outer=outer, lame_lambda=lam, shear_mu=mu,
                                 source_bulk=source_bulk, unloaded_pressure=unloaded),
                free_solution=dict(effective_pressure=pressure, surface_displacement=displacement,
                                   trace_all_shell=trace, differential_trace=0,
                                   near_shear=-3*shear_coeff/(2*a)**3,
                                   far_shear=-3*shear_coeff/(4*a)**3,
                                   interaction_work_shell=shell_energy,
                                   internal_source_energy_change=source_energy_change),
                radial_finite_elements=rows)


def equal_values(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(equal_values(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_values(v, b[k]) for k, v in a.items())
    return math.isclose(a, b, rel_tol=5e-8, abs_tol=1e-18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        assert equal_values(run(), json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3060 free shell with compressible source: analytic and finite-element checks passed")
    else:
        print(json.dumps(run(), indent=2))
