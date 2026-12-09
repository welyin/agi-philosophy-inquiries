"""From measured clamp-current spectrum and contact to polarized cubic-link response."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def operators(phi):
    t = CFG["real_bonds"]
    forward = np.diag(t[:3],-1).astype(complex)
    forward[0,-1] = t[-1]
    forward *= np.exp(1j*phi/4)
    h = np.diag(CFG["onsite"])-forward-forward.conj().T
    cur = 1j*(forward-forward.conj().T)/4
    contact = (forward+forward.conj().T)/16
    return h,cur,contact


def single_ring(phi):
    h,cur,contact = operators(phi)
    energy, vec = np.linalg.eigh(h)
    thermal = np.exp(-CFG["beta"]*(energy-energy[0]))
    population = thermal/thermal.sum()
    current = vec.conj().T@cur@vec
    d = float(population@np.diag(vec.conj().T@contact@vec).real)
    i,j = np.array(list(combinations(range(len(energy)),2))).T
    gap = energy[j]-energy[i]
    osc = 2*(population[i]-population[j])*abs(current[i,j])**2*gap
    diag = np.diag(current).real
    iso_correction = CFG["beta"]*(population@(diag*diag)-(population@diag)**2)
    return energy,population,current,gap,osc,d,iso_correction


def calibrate():
    energy,pop,cur,gap,osc,d,iso_corr = single_ring(0)
    cfg = CFG["closed_ring_samples"]
    times = cfg["start"]+cfg["step"]*np.arange(cfg["count"])
    trace = []
    for t in times:
        evolved = (np.exp(1j*energy*t)[:,None]*cur)*np.exp(-1j*energy*t)[None,:]
        trace.append(-2*np.imag(pop@np.diag(evolved@cur)))
    sine = np.sin(np.outer(times,gap))
    fit = np.linalg.lstsq(sine,trace,rcond=None)[0]*gap
    np.testing.assert_allclose(fit,osc,rtol=1e-9,atol=2e-15)
    # Actual signed flux steps: quench the Hamiltonian and read its flux-conjugate current.
    _,v0 = np.linalg.eigh(operators(0)[0])
    initial = (v0*pop)@v0.conj().T
    def step_response(eps):
        records = []
        occupations = []
        for sign in (-1,1):
            h,I,_ = operators(sign*eps)
            levels,v = np.linalg.eigh(h)
            rho = v.conj().T@initial@v
            current = v.conj().T@I@v
            one = []
            for t in np.r_[0.,times]:
                phase = np.exp(-1j*levels*t)
                one.append(float(np.trace(((phase[:,None]*rho)*phase.conj())@current).real))
            records.append(np.array(one))
            phase = np.exp(-1j*levels*CFG["impulse_times"][1])
            occupations.append(np.diag(v@((phase[:,None]*rho)*phase.conj())@v.conj().T).real)
        return (records[1]-records[0])/(2*eps), (occupations[1]-occupations[0])/(2*eps)
    (coarse,site0),(fine,site1) = [step_response(e) for e in cfg["small_clamped_flux_steps"]]
    assert cfg["small_clamped_flux_steps"][0] == 2*cfg["small_clamped_flux_steps"][1]
    steps = (4*fine-coarse)/3
    measured_d = -steps[0]
    step_design = (1-np.cos(np.outer(times,gap)))/gap**2
    measured_s = np.linalg.lstsq(step_design,steps[1:]+measured_d,rcond=None)[0]
    np.testing.assert_allclose(measured_s,osc,atol=1e-10,rtol=0)
    np.testing.assert_allclose(measured_d,d,atol=1e-11,rtol=0)
    result = {"energies":energy.tolist(),"populations":pop.tolist(),
              "energy_gaps":gap.tolist(),"reconstructed_oscillator_strengths":fit.tolist(),
              "direct_contact":d,"static_frozen_stiffness": d-np.sum(fit/gap**2),
              "contact_from_immediate_flux_step":measured_d,
              "oscillator_strengths_from_finite_quenches":measured_s.tolist(),
              "single_orientation_site_responses_to_flux_step":((4*site1-site0)/3).tolist(),
              "max_step_current_difference_to_half_step_after_normalizing":
                  float(max(abs(fine-coarse))),
              "isothermal_additional_subtraction":iso_corr,
              "sine_decode_condition":np.linalg.cond(sine),
              "highest_frequency_limit_current_per_flux":-d}
    _,pb,ib,gb,sb,db,cb = single_ring(CFG["clamped_flux_bias"])
    result["biased_static"] = {"mean_current":pb@np.diag(ib).real,"contact":db,
            "frozen_stiffness":db-np.sum(sb/gb**2),
            "isothermal_stiffness":db-np.sum(sb/gb**2)-cb}
    return gap,measured_s,measured_d,result


def modes(kz,K,gap,strength,d):
    U = CFG["U"]
    curl_xy_sq = 8.
    curl_total_sq = curl_xy_sq+4*np.sin(kz/2)**2
    bare_sq = U*K*curl_total_sq
    drive_sq = U*curl_xy_sq
    matrix = np.diag(np.r_[bare_sq+drive_sq*d,gap**2])
    matrix[0,1:] = matrix[1:,0] = -np.sqrt(drive_sq*strength)
    sq,vec = np.linalg.eigh(matrix)
    assert sq[0]>0
    freq,weight = np.sqrt(sq),vec[0]**2
    np.testing.assert_allclose(weight.sum(),1)
    np.testing.assert_allclose(weight@sq,matrix[0,0])
    np.testing.assert_allclose(weight@(sq*sq)-(weight@sq)**2,drive_sq*strength.sum(),atol=1e-12)
    np.testing.assert_allclose(weight@(1/sq),1/(bare_sq+drive_sq*(d-np.sum(strength/gap**2))))
    return freq,weight,float(np.sqrt(bare_sq))


def wave(freq,weight,times):
    return (np.sin(np.outer(times,freq))/freq)@weight


def mode_report(kz,K,gap,strength,d):
    times = np.array(CFG["impulse_times"])
    freq,w,bare = modes(kz,K,gap,strength,d)
    bright = wave(freq,w,times)
    empty = np.sin(times*bare)/bare if bare else times
    out = {"kz_over_pi":kz/np.pi,"K":K,"bare_frequency":bare,
           "bright_frequencies":freq.tolist(),"bright_link_spectral_fractions":w.tolist(),
           "bright_amplitude_after_unit_velocity_impulse":bright.tolist()}
    if kz == 0:
        out.update({"dark_frequency":bare,"dark_amplitude":empty.tolist(),
                    "crossed_45deg_analyzer":((bright-empty)/2).tolist()})
    return out


def compute():
    gap,strength,d,clamp = calibrate()
    K,U = CFG["K"],CFG["U"]
    reports = [mode_report(kz,k,gap,strength,d)
               for kz,k in [(0,K),(np.pi,K),(0,CFG["spectroscopy_K_holdout"]),
                            (np.pi,CFG["spectroscopy_K_holdout"]),(0,0.)]]
    Nz = CFG["box"][2]
    kz = 2*np.pi*np.arange(Nz)/Nz
    times = np.array(CFG["impulse_times"])
    traveling,empty = [],[]
    for k in kz:
        freq,w,bare = modes(k,K,gap,strength,d)
        traveling.append(wave(freq,w,times))
        empty.append(np.sin(times*bare)/bare)
    layer = {}
    for n in CFG["layer_readouts"]:
        coeff = np.cos(n*kz)/Nz
        layer[str(n)] = {"with_rings":(coeff@traveling).tolist(),
                         "undoped":(coeff@empty).tolist()}
    # A uniform persistent four-site ring has commuting flux Hamiltonians.
    # Match its isolated static curvature without using any dynamical spectra.
    stiff = clamp["static_frozen_stiffness"]
    lo,hi = 0.,2.
    for _ in range(60):
        mid = (lo+hi)/2
        if mid*np.tanh(CFG["beta"]*mid)/8 < stiff:
            lo = mid
        else:
            hi = mid
    uniform = {"hopping":(lo+hi)/2,"clamped_static_isolated_curvature":stiff,
               "single_bright_frequency_original_K":np.sqrt(8*U*(K+stiff)),
               "single_bright_frequency_reduced_K":np.sqrt(8*U*(CFG["spectroscopy_K_holdout"]+stiff))}
    return {"clamped_ring":clamp,"polarizations":reports,"bright_layer_impulse":layer,
            "uniform_ring_control":uniform,
            "zero_bare_K_static_xy_stiffness":clamp["static_frozen_stiffness"],
            "static_xy_to_empty_magnetic_stiffness_ratio":1+clamp["static_frozen_stiffness"]/K,
            "unit_geometry_moment_variance":8*U*strength.sum()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key,value in a.items():
            compare(value,b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = compute()
    path = HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3296 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
