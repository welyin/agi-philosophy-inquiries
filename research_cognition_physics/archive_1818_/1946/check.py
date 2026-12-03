"""Static finite-volume material response of paid charged pairs, with a held-out wave."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def laplacian_spectrum(side):
    return sum(4*np.sin(np.pi*axis/side)**2 for axis in np.indices((side,)*3))


def material_charge(potential, free_count, tether_count, beta):
    plus = np.exp(-beta*potential)
    minus = np.exp(beta*potential)
    charge = free_count*(plus/plus.sum()-minus/minus.sum())
    bonds = [(axis, step, plus*np.roll(minus,-step,axis))
             for axis, step in itertools.product(range(3),(-1,1))]
    total = sum(weight.sum() for _,_,weight in bonds)
    for axis,step,weight in bonds:
        charge += tether_count*(weight-np.roll(weight,step,axis))/total
    assert abs(charge.sum()) < 1e-10
    return charge


def finite_field(config, mode, eigenvalues, kernel):
    size, beta, g = config["sites_per_axis"], config["inverse_temperature"], config["bare_poisson_coefficient"]
    nf, count = config["free_pairs_per_replica"], config["pairs_per_replica"]
    amplitude = config["weak_potential_cosine_amplitude"]
    coord = sum(v*x for v,x in zip(mode,np.indices(eigenvalues.shape)))
    source = amplitude*np.cos(2*np.pi*coord/size)
    potential = source.copy()
    for iteration in range(300):
        charge = material_charge(potential,nf,count-nf,beta)
        residual = potential-source-np.fft.ifftn(kernel*np.fft.fftn(charge)).real
        if np.max(abs(residual))<1e-12:
            break
        potential -= .3*residual
    else:
        raise AssertionError("Field equation did not converge")
    rhat = np.fft.fftn(residual)
    norm2 = float(np.sum(abs(rhat)**2*eigenvalues/g)/size**3)
    z = float(eigenvalues[tuple(mode)])
    coeff_error = math.sqrt(g/(size**3*z)*norm2)
    finite_ratio = (np.fft.fftn(potential)[tuple(mode)]/np.fft.fftn(source)[tuple(mode)]).real
    assert coeff_error < 1e-10
    return float(finite_ratio)


def finite_coulomb(example):
    side, g = example["sites_per_axis"], example["bare_poisson_coefficient"]
    z = laplacian_spectrum(side)
    kernel = np.divide(1., z, out=np.zeros_like(z), where=z>0)
    green = np.fft.ifftn(kernel).real
    mode = tuple(example["mode"])
    coord = sum(k*x for k,x in zip(mode,np.indices(z.shape)))
    contrast = 2*(1-np.cos(2*np.pi*coord/side))
    weights = np.exp(g*(green-green.max()))
    free = np.sum(weights*contrast)/weights.sum()
    fixed = np.mean([contrast[tuple(step*(np.arange(3)==ax))] for ax,step in itertools.product(range(3),(-1,1))])
    assert abs(fixed-2)<1e-12 and 0<free<fixed
    return {"wave_lattice_eigenvalue":float(z[mode]),"native_mobile_pair_charge_variance":float(free),
            "native_rigid_pair_charge_variance":float(fixed),
            "native_mobile_external_potential_ratio":float(1-g*free/(side**3*z[mode])),
            "native_rigid_external_potential_ratio":float(1-g*fixed/(side**3*z[mode]))}


def calculate(config):
    side, g, beta = config["sites_per_axis"], config["bare_poisson_coefficient"], config["inverse_temperature"]
    volume, count = side**3, config["pairs_per_replica"]
    density, fraction = count/volume, config["free_pairs_per_replica"]/count
    assert config["spacing"] == config["charge_unit"] == 1
    eigen = laplacian_spectrum(side)
    kernel = np.divide(g,eigen,out=np.zeros_like(eigen),where=eigen>0)
    green0 = float(kernel.mean()/g)
    kappa2 = 2*g*beta*density
    def ratio(z, u, coef=kappa2):
        return 1/(1+coef*(u/z+(1-u)/6))
    modes = [config[k] for k in ("calibration_composition_blind","calibration_composition_sensitive","withheld_mode")]
    data = []
    for mode in modes:
        z = float(eigen[tuple(mode)])
        t = ratio(z,fraction)
        # Direct one-pair displacement sum, including both physical constituents.
        direct_free = np.mean(2*(1-np.cos(2*np.pi/side*sum(x*k for x,k in zip(np.indices(eigen.shape),mode)))))
        direct_tether = np.mean([2*(1-np.cos(2*np.pi*k/side)) for k in mode])
        assert abs(direct_free-2)<1e-12 and abs(direct_tether-z/3)<1e-12
        nonlinear = finite_field(config,mode,eigen,kernel)
        m_bound = math.ceil(4*count*g**2*green0/(volume*z*config["replica_rms_target_per_fourier_read"]**2))
        data.append({"mode":mode,"z":z,"mobile":ratio(z,1),"tether":ratio(z,0),
                     "mixture":t,"finite_cosine_mixture":nonlinear,
                     "sufficient_replicas_for_requested_single_mode_rms":m_bound})
    zlow, ztest = data[1]["z"],data[2]["z"]
    basis_t,low_t = data[0]["mixture"],data[1]["mixture"]
    A = 6*(1/basis_t-1)
    u = ((1/low_t-1)/A-1/6)/(1/zlow-1/6)
    assert abs(A-kappa2)<1e-12 and abs(u-fraction)<1e-12
    w = (1/ztest-1/6)/(1/zlow-1/6)
    def extrapolate(tab,tlow):
        return 1/(1+(1-w)*(1/tab-1)+w*(1/tlow-1))
    assert abs(extrapolate(basis_t,low_t)-data[2]["mixture"])<1e-12
    err = config["measurement_ratio_absolute_error"]
    prediction = [extrapolate(basis_t+offset,low_t+offset) for offset in (-err,err)]
    jeans = config["common_massattraction_example"]
    density_response = 2*beta*density*jeans["site_rest_energy"]**2*(fraction+(1-fraction)*(2-zlow/6))
    return {"modes":data,"total_paid_birth_units_per_replica":config["birth_work_per_pair"]*count,
            "pair_binding_reversible_cost_per_pair_kBT":math.log(volume/6),
            "fraction_inferred_from_two_reads":u,"kappa_squared_from_blind_read":A,
            "withheld_linear_prediction_from_both_read_budgets":prediction,
            "withheld_interpolation_weight_on_low_in_inverse_response":w,
            "example_low_mode_Jeans_gE_chiE":jeans["dimensionless_g_E"]*density_response,
            "alternative_finite_native_coulomb":finite_coulomb(config["finite_native_example"])}


def rounded(tree):
    if isinstance(tree,dict):
        return {k:rounded(v) for k,v in tree.items()}
    if isinstance(tree,list):
        return [rounded(v) for v in tree]
    if isinstance(tree,(float,np.floating)):
        return float(f"{tree:.10g}")
    return tree


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    wire=json.dumps(result,indent=2,sort_keys=True)+"\n"
    location=HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(location.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Stored 1946 results differ")
    else:
        location.write_text(wire,encoding="utf-8")
    print("1946 mobile/bound screening",hashlib.sha256(wire.encode()).hexdigest()[:12])
