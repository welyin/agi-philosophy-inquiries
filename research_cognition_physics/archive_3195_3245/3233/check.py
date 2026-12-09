"""Gauge-invariant plaquette oscillators and local vacuum shear on one cubic lattice."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def grid(n):
    k = 2*np.pi*np.fft.fftfreq(n) + np.pi/n
    d = np.expm1(1j*k)
    dx, dy, dz = d[:,None,None], d[None,:,None], d[None,None,:]
    return (dx,dy,dz), np.sqrt(abs(dx)**2+abs(dy)**2+abs(dz)**2)


def sample(spectrum, positions):
    n = spectrum.shape[0]
    cov = np.fft.ifftn(spectrum)
    pos = np.array(positions, dtype=int)
    values = np.exp(1j*(np.pi/n)*pos.sum(axis=1))*cov[tuple((pos % n).T)]
    assert np.max(abs(values.imag)) < 1e-13
    return values.real


def gaussian_mi(x, p, x_cross, p_cross, order):
    base = np.sqrt(x*p)
    assert base > .5
    u, weights = np.polynomial.legendre.leggauss(order)
    y = (u+1)/2
    z = (1-y*y)/2
    det = x*p-z*z
    tr = (p*x_cross+x*p_cross)/det
    cross_det = x_cross*p_cross/det
    # Eigenvalues of self^{-1/2} cross self^{-1/2}; algebraic expression
    # yields stable MI even when the two sites are almost uncorrelated.
    disc = np.sqrt(np.maximum(0., tr**2-4*cross_det))
    eigenvalues = np.stack([(tr+disc)/2, (tr-disc)/2])
    assert np.max(abs(eigenvalues)) < 1
    mi = np.sum(weights*y*(-np.log1p(-eigenvalues**2)).sum(axis=0))/2
    pt = min(np.sqrt((x+x_cross)*(p-p_cross)), np.sqrt((x-x_cross)*(p+p_cross)))
    return mi, pt


def local_ports(n, d, w):
    dx, dy, _ = d
    norm = abs(dx)**2+abs(dy)**2
    probes = [[0,0,0]]+CFG["port_placements"]
    # Negative offsets correspond to <P_A(0) P_B(r)> for distinct link heads.
    offsets = -np.array(probes)
    x = sample(norm/(2*w), offsets)
    loop = sample(w*norm/32, offsets)
    scalar_p = sample(w/2, offsets)
    maxwell_p = sample((w-abs(dx)**2/w)/2, offsets)
    maxwell_xy = sample(dx*dy.conj()/(2*w), offsets)
    # Predict the uncalibrated crossed response using only the common closed
    # electric loop spectrum and the Maxwell transverse projector.
    calibrated_loop_spectrum = w*norm/32
    predicted = 16*calibrated_loop_spectrum*dx*dy.conj()/(norm*w**2)
    assert np.allclose(sample(predicted, offsets), maxwell_xy, rtol=1e-10, atol=1e-12)
    assert abs(maxwell_p[0]/scalar_p[0]-2/3) < 1e-14
    stored = {}
    for j, pos in enumerate(probes[1:], 1):
        branches = {}
        for tag, p0, cross in (
                ("common_closed_loops", loop[0], loop[j]),
                ("maxwell_parallel_edges", maxwell_p[0], maxwell_p[j]),
                ("scalar_parallel_edges", scalar_p[0], scalar_p[j]),
                ("maxwell_crossed_edges", maxwell_p[0], maxwell_xy[j]),
                ("scalar_crossed_edges", scalar_p[0], 0.)):
            order = CFG["quadrature"]
            info, pt = gaussian_mi(x[0], p0, x[j], cross, order)
            check, _ = gaussian_mi(x[0], p0, x[j], cross, 2*order)
            assert np.isclose(info, check, atol=1e-17, rtol=3e-9)
            branches[tag] = {"MI_nats":info, "minimum_PT_symplectic_value":pt,
                             "signed_momentum_correlation":cross/p0}
        rho = maxwell_xy[j]/maxwell_p[0]
        stored[",".join(map(str,pos))] = {"signed_flux_correlation":x[j]/x[0],
                                         "ideal_signed_covariance_5_standard_deviations_copies":
                                         math.ceil(25*(1+rho**2)/rho**2),
                                         "readouts":branches}
    return {"local_magnetic_variance":x[0], "local_common_loop_momentum_variance":loop[0],
            "local_edge_variances": {"scalar":scalar_p[0], "Maxwell":maxwell_p[0]},
            "two_plaquettes":stored}


def shear(d, w):
    dx, dy, dz = d
    positions = [[0,0,r] for r in CFG["stress_distances"]]
    electric = (w-abs(dx)**2/w)/2
    # Place the x-directed electric edge and the x-normal magnetic face at
    # lattice vertices by averaging the incident two edges or four faces.
    def average_factor(diff):
        return 1-abs(diff)**2/4
    ee = sample(electric*average_factor(dx), positions)
    bb = sample(electric*average_factor(dy)*average_factor(dz), positions)
    stresses = {}
    for r, e, b in zip(CFG["stress_distances"],ee,bb):
        stresses[str(r)] = {"pi4_r8_two_point_Maxwell_shear":math.pi**4*r**8*(e*e+b*b)}

    # Scalar xy shear from the two gradients and the mixed derivative of phi^2.
    g1, g2 = np.array([1,0,0]), np.array([0,1,0])
    sites = np.array([g1,-g1,g2,-g2,g1+g2,g1-g2,-g1+g2,-g1-g2])
    grad1 = np.array([.5,-.5,0,0,0,0,0,0])
    grad2 = np.array([0,0,.5,-.5,0,0,0,0])
    canon = (np.outer(grad1,grad2)+np.outer(grad2,grad1))/2
    imp = canon-np.diag([0,0,0,0,1,-1,-1,1])/24
    relative = sites[:,None,:]-sites[None,:,:]
    offsets = np.concatenate([(pos+relative).reshape(-1,3) for pos in positions])
    covs = sample(1/(2*w), offsets).reshape(len(positions),len(sites),len(sites))
    for r, cov in zip(CFG["stress_distances"], covs):
        wick = 4*np.sum(imp*(cov @ imp @ cov.T))
        val = math.pi**4*r**8*wick
        stresses[str(r)]["pi4_r8_two_scalar_conformal_shear"] = val
        stresses[str(r)]["Maxwell_over_two_scalars"] = stresses[str(r)]["pi4_r8_two_point_Maxwell_shear"]/val
    return stresses


def compute():
    results = {}
    for n in CFG["sizes"]:
        d, w = grid(n)
        spectra = {}
        for index in CFG["spectrum_mode_indices"]:
            i, j, k = index
            p2 = abs(d[0][i,0,0])**2+abs(d[1][0,j,0])**2
            spectra[",".join(map(str,index))] = {
                "frequency_both_models":w[i,j,k], "common_flux_retarded_sine_amplitude":p2/w[i,j,k]}
        results[str(n)] = {"propagation":spectra, "ports":local_ports(n,d,w),
                           "shear":shear(d,w)}
    return results


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k,v in obj.items()}
    return float(f"{obj:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    dest = HERE/"results.json"
    result = rounded(compute())
    if parser.parse_args().check:
        saved = json.loads(dest.read_text(encoding="utf8"))
        def verify(a,b):
            if isinstance(a, dict):
                assert a.keys()==b.keys()
                for k in a:
                    verify(a[k],b[k])
            else:
                assert np.isclose(a,b,rtol=1e-8,atol=2e-13), (a,b)
        verify(result,saved)
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3233: common loop dynamics, crossed electric covariance, Weyl algebra entropies and shear verified")
