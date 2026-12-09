"""Independent winding lift, continuum chiral state, and extra-connection tests."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text(encoding="utf8"))


def uniform_section(x, y):
    out = np.zeros(np.broadcast(x,y).shape, complex)
    for n in range(-6,7):
        out += np.exp(2j*np.pi*n*y-np.pi*(x-n)**2)
    return out


def lattice_control(size):
    # A single compact flux on a periodic grid; here positive plaquette phase
    # uses transport to the forward neighbour. Orientation of the Dirac blocks
    # does not affect the finite square-matrix obstruction.
    links = np.ones((2,size,size),complex)
    for x,y in itertools.product(range(size),repeat=2):
        links[1,x,y] = np.exp(2j*np.pi*x/size**2)
        if x == size-1:
            links[0,x,y] = np.exp(-2j*np.pi*y/size)
    trans = [np.zeros((size**2,size**2),complex) for _ in range(2)]
    flux = 0.
    for x,y in itertools.product(range(size),repeat=2):
        xp,yp = (x+1)%size,(y+1)%size
        plaq = links[0,x,y]*links[1,xp,y]/(links[0,x,yp]*links[1,x,y])
        flux += np.angle(plaq)/math.tau
        trans[0][size*x+y,size*xp+y] = links[0,x,y]
        trans[1][size*x+y,size*x+yp] = links[1,x,y]
    dx,dy = [(u-u.conj().T)/2 for u in trans]
    dplus = dx + 1j*dy
    s = np.linalg.svd(dplus,compute_uv=False)
    t = np.linalg.svd(dplus.conj().T,compute_uv=False)
    np.testing.assert_allclose(s,t,atol=3e-14)
    return flux, int(np.sum(s < .3)), int(np.sum(t < .3))


def calculate():
    cfg = read("../../archive_2824_2842/2828/inputs.json")
    old = read("../../archive_2824_2842/2828/results.json")
    err = Fraction(str(cfg["declared_maximum_flux_error_cycles"]))
    cap = Fraction(str(cfg["certified_total_magnetic_energy_upper_in_uniform_one_flux_units"]))
    one = Fraction(1,3)
    allowed = []
    excluded = []
    # 3*x_i^2 <= cap implies |x_i|<1, so only lifts -1,0 can occur.
    assert cap < 3 and one-err>0
    for k in itertools.product((-1,0),repeat=3):
        lower = 3*sum((abs(one+n)-err)**2 for n in k)
        if lower <= cap:
            allowed.append(1+sum(k))
        else:
            excluded.append(lower)
    assert allowed == [1]
    np.testing.assert_allclose(float(min(excluded)),old["lifted_product_energy_lower_after_phase_error"])
    groups = [d for d in (1,2,3,6) if all(n % (6//d) == 0 for n in allowed)]
    assert groups == [6]
    energy_minima = [1,1+2*np.pi**2*.1**2]
    # A small nonuniform perturbation on y only retains each strip flux.
    def phi(y):
        return .1*np.cos(math.tau*y)
    def phi_y(y):
        return -.1*math.tau*np.sin(math.tau*y)
    def section(x,y):
        return np.exp(-phi(y))*uniform_section(x,y)
    # Numeric first-order equation at interior and boundary points.
    pts = np.arange(23)/23
    x,y = np.meshgrid(pts,pts,indexing="ij")
    h = 1.6e-5
    f = section(x,y)
    dx = (section(x+h,y)-section(x-h,y))/(2*h)
    dy = (section(x,y+h)-section(x,y-h))/(2*h)
    residual = dx+1j*dy+(math.tau*x+1j*phi_y(y))*f
    assert np.max(abs(residual)) < 3e-8
    assert np.max(abs(section(x+1,y)-np.exp(1j*math.tau*y)*f)) < 2e-14
    assert np.max(abs(section(x,y+1)-f)) < 2e-14
    # Uniform analytic oscillator levels in units of two times the field.
    energy_window = 2.5
    up = sum(level <= energy_window for level in range(5))
    down = sum(level+1 <= energy_window for level in range(5))
    assert (up,down)==(3,2)
    flux, lu, ld = lattice_control(6)
    assert abs(flux-1)<1e-12 and lu==ld
    metric = np.array([[2.,1.],[1.,1.]])
    charge = np.array([1.,1.])
    hidden_flux = np.array([0.,1.])
    eig = np.linalg.eigvalsh(metric)
    assert min(eig)>0
    e2 = charge @ np.linalg.solve(metric,charge)
    phase = charge @ hidden_flux
    ratio = e2*(hidden_flux @ metric @ hidden_flux)
    assert e2==phase==ratio==1
    return {"certified_flux":allowed[0],"allowed_group_orders":groups,
            "minimum_cell_energy_bound_with_nonzero_lift":float(min(excluded)),
            "energies_uniform_and_nonuniform":energy_minima,
            "sampled_Dplus_residual":np.max(abs(residual)),
            "uniform_window_counts":[up,down],"naive_finite_lattice":{
                "principal_flux":flux,"paired_counts":[lu,ld]},
            "hidden_example":{"positive_K_eigenvalues":eig.tolist(),
                              "EM_and_hidden_winding":hidden_flux.tolist(),
                              "measured_winding":phase,"charge_norm":e2,
                              "field_energy_ratio":ratio,"probe_index":int(phase)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    current = calculate()
    if parser.parse_args().check:
        expected = read("independent_results.json")
        def verify(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:
                    verify(x[k],y[k])
            else:
                np.testing.assert_allclose(x,y,rtol=.005 if 0<np.max(np.abs(x))<1e-7 else 1e-10,
                                           atol=2e-13)
        verify(current,expected)
        print("2904 independent lift, continuum, paired lattice and hidden connection checks passed")
    else:
        print(json.dumps(current,indent=2,allow_nan=False))
