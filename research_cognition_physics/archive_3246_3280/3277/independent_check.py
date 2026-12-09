"""Uniform magnetic-flux energy and optical dipole sum of the filled Wilson band."""
import argparse
import importlib.util
import json
import os
from math import pi, sqrt
from pathlib import Path

# Hermitian eigensolvers below act on many medium-size matrices, one by one.
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
SIGMA = [np.array([[0., 1.], [1., 0.]]),
         np.array([[0., -1j], [1j, 0.]]), np.diag([1., -1.])]


def even_axis(n):
    x, w = leggauss(n)
    return pi*(1+x)/2, w/2


def zero_field(n, p):
    m,t,r = p
    x, weights = even_axis(n)
    k = (x[:,None,None], x[None,:,None], x[None,None,:])
    weight = weights[:,None,None]*weights[None,:,None]*weights[None,None,:]
    mass = m + r*sum(1-np.cos(a) for a in k)
    e = np.sqrt(mass**2 + t*t*sum(np.sin(a)**2 for a in k))
    norm = (t*np.cos(k[0]))**2 + (r*np.sin(k[0]))**2
    parallel = ((t*t*np.sin(k[0])*np.cos(k[0])+mass*r*np.sin(k[0]))/e)**2
    strength = 2*(norm-parallel)  # sum over two occupied and two empty states
    gap = 2*e
    return float(-2*np.sum(weight*e)), float(np.sum(weight*2*strength/gap**3))


def magnetic_energy(denom, phases, n, params, sign=1):
    """Energy/cell from a 2Q magnetic block and chiral partner at flux sign*2pi/Q."""
    m,t,r = params
    kx_cell, ky_cell = phases
    sites = np.arange(denom)
    k_y = (ky_cell + sign*2*pi*sites)/denom
    orbital = 2*sites[:,None] + np.arange(2)[None,:]
    same_left = orbital[:,:,None]
    same_right = orbital[:,None,:]
    next_right = np.roll(orbital,-1,axis=0)[:,None,:]
    one_way = (t*SIGMA[0]/1j - r*SIGMA[2])/2
    phases_x = np.ones(denom,complex)
    phases_x[-1] = np.exp(1j*kx_cell)
    h = np.zeros((2*denom,2*denom),complex)
    h[same_left,next_right] = phases_x[:,None,None]*one_way
    h += h.conj().T.copy()
    h[same_left,same_right] = (t*np.sin(k_y)[:,None,None]*SIGMA[1]
                               + (m+r*(2-np.cos(k_y)))[:,None,None]*SIGMA[2])
    z, weights = even_axis(n)
    diag_z = np.tile([1.,-1.], denom)
    density = 0.
    for kz, weight in zip(z,weights):
        row = h.copy()
        row.flat[::row.shape[0]+1] += r*(1-np.cos(kz))*diag_z
        eigen = np.linalg.eigvalsh(row)
        density -= weight*np.sum(np.sqrt(eigen**2+(t*np.sin(kz))**2))/denom
    return float(density)


def optical_shell(p, pole, bracket):
    m,t,r = p
    w = pole["omega"]/2
    k, weights = even_axis(32)
    x,y,z = k[:,None,None],k[None,:,None],k[None,None,:]
    weight = weights[:,None,None]*weights[None,:,None]*weights[None,None,:]
    sx,sy = t*np.sin(x),t*np.sin(y)
    vx,vm = t*np.cos(x),r*np.sin(x)
    vv = vx**2+vm**2
    common_mass = m+r*(2-np.cos(x)-np.cos(y))
    def band(z_shift):
        mass = common_mass+r*(1-np.cos(z_shift))
        sz = t*np.sin(z_shift)
        e = np.sqrt(sx**2+sy**2+sz**2+mass**2)
        return mass,sz,e,(sx*vx+mass*vm)/e

    mass,_,e,_ = band(z)
    # Same-link Peierls curvature, with its expectation in both filled states.
    dia = np.sum(weight*2*(sx*sx-mass*r*np.cos(x))/e)
    def transverse(q):
        ma,za,ea,va = band(z+q/2)
        mb,zb,eb,vb = band(z-q/2)
        dot = (sx*sx+sy*sy+za*zb+ma*mb)/(ea*eb)
        gap = ea+eb
        spectral = 2*gap*(vv*(1+dot)-2*va*vb)
        denominator = gap*gap-w*w
        return dia-np.sum(weight*spectral/denominator),np.sum(weight*spectral/denominator**2)

    lo,hi = bracket
    assert transverse(lo)[0] < 0 < transverse(hi)[0]
    for _ in range(43):
        mid = (lo+hi)/2
        if transverse(mid)[0] < 0:
            lo = mid
        else:
            hi = mid
    qstar = (lo+hi)/2
    _,kappa = transverse(qstar)
    # The independent material triangle is still the one from 3272. The new
    # photon normalization is obtained at the new pole of this same link.
    spec = importlib.util.spec_from_file_location("axial_triangle", HERE.parent/"3272"/"check.py")
    dm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dm)
    kxy = dm.kernel(34,w,qstar,(1,0),(0,1),p)
    line = pole["aux_one_quantum_weight_times_N"]
    return {"q_at_half_neutral_energy": qstar, "minus_dK_domega2": kappa,
            "N_times_single_link_mode_weight": 1/(2*w*kappa), "K_xy": kxy,
            "absolute_M_xy_times_sqrt_NV": abs(kxy)*sqrt(line)/(2*w*kappa)}


def calc():
    data = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    load = lambda k: json.loads((HERE/data[k]).read_text(encoding="utf-8"))
    fit = load("band_results")["calibrated_hopping_and_wilson"]
    p = [load("band_inputs")["mass_rest_gap_half"], *fit]
    zero = [zero_field(n, p) for n in data["zero_field_orders"]]
    assert abs(zero[-1][0]-zero[-2][0]) < 5e-12
    sea, epsilon = zero[-1]
    phases, nz = data["twist_kx_and_ky_cell_phases"], data["z_gauss_order"]
    measured = {}
    fields = []
    responses = []
    for denom in data["flux_denominators"]:
        b = 2*pi/denom
        energy = magnetic_energy(denom,phases,nz,p)
        kappa = 2*(energy-sea)/b**2
        measured[str(denom)] = {"flux_per_plaquette": b, "energy_increase": energy-sea,
                                "twice_energy_increase_over_B_squared": kappa}
        fields.append(b)
        responses.append(kappa)
    denom = data["flux_denominators"][0]
    holdout = magnetic_energy(denom,data["holdout_cell_phases"],nz,p)
    reversed_field = magnetic_energy(denom,phases,nz,p,sign=-1)
    energy_ref = sea + measured[str(denom)]["energy_increase"]
    assert max(abs(holdout-energy_ref), abs(reversed_field-energy_ref)) < 1e-10
    # Compare successive three-point extrapolations in B^2 and a linear extrapolation.
    field2 = np.array(fields)**2
    last3 = float(np.polynomial.polynomial.polyfit(field2[-3:], responses[-3:], 2)[0])
    first3 = float(np.polynomial.polynomial.polyfit(field2[-4:-1], responses[-4:-1], 2)[0])
    last2 = float(np.polynomial.polynomial.polyfit(field2[-2:],responses[-2:],1)[0])
    assert all(k>0 for k in responses) and abs(last3/first3-1)<.01 and abs(last3/last2-1)<.01
    large_flux = {}
    for denom in data["strong_flux_denominators"]:
        estimates = []
        for n in data["magnetic_zone_twist_orders"]:
            angles = 2*pi*np.arange(n)/n
            estimates.append(float(np.mean([magnetic_energy(denom,(x,y),nz,p)
                                            for x in angles for y in angles])))
        assert abs(estimates[0]-estimates[1]) < 2.e-6
        large_flux[str(denom)] = {"energy_per_cell": estimates[-1],
                                  "energy_increase": estimates[-1]-sea}
    # Refine the remaining continuous momentum integral at an intermediate flux.
    z_test = magnetic_energy(243,phases,nz+4,p)
    z_check = abs(z_test-sea-measured["243"]["energy_increase"])
    assert z_check < 1.e-11
    pole = load("neutral_pole_results")["integration_orders"][data["pole_and_residue_order"]]["qz_in_pi"]["0.0"]
    return {"zero_field_occupied_energy_per_cell": sea, "electric_dipole_oscillator_sum": epsilon,
            "uniform_flux_data": measured, "flux_sign_and_twist_energy_tests_below_1e-10": True,
            "coarse_flux_averaged_over_magnetic_zone": large_flux, "z_refinement_energy_test_below_1e-11": True,
            "kappa_quadratic_extrapolations_earlier_later": [first3,last3],
            "kappa_linear_last_two": last2, "inferred_long_wave_speed": sqrt(last3/epsilon),
            "joint_axial_two_photon_readout": optical_shell(p,pole,data["axial_link_root_bracket"])}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(i) for i in x]
    return float(f"{x:.11g}") if isinstance(x,(float,np.floating)) else x


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(i,j) for i,j in zip(a,b))
    if isinstance(a,bool):
        return a is b
    return np.isclose(a,b,rtol=1e-8,atol=1e-12)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    report=rounded(calc())
    file=HERE/"independent_results.json"
    if args.check:
        assert close(report,json.loads(file.read_text(encoding="utf-8")))
        print("3277 finite plaquette flux, sign, twists and electric oscillator sum verified")
    else:
        file.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
