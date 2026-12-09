"""One local auxiliary against all modes, including thermal spectator noise."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lattice(device):
    shell = {}
    blocks = []
    integer_v = (0,1,3,4,3,1)
    star = Fraction(32,3)
    resonant = []
    for m in product(range(6),repeat=3):
        if m == (0,0,0):
            continue
        v = np.array([integer_v[i] for i in m])
        factor = [1 + Fraction(int(s),12) for s in v]
        trace = sum(h*(int(v.sum())-int(s)) for h,s in zip(factor,v))
        det = int(v.sum())*sum(int(v[i])*factor[(i+1)%3]*factor[(i+2)%3] for i in range(3))
        if star*star-trace*star+det == 0:
            resonant.append(list(m))
        x,y,z = np.sqrt(v)
        c = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        raw, eigen = np.linalg.eigh(c.T @ np.diag(1+v/12) @ c)
        vals, vectors = raw[1:], eigen[:,1:]
        labels = []
        for i in range(2):
            key = round(float(vals[i]),9)
            labels.append(key)
            if key not in shell:
                shell[key] = [0.,0,float(vals[i])]
            shell[key][0] += vectors[2,i]**2
            shell[key][1] += 1
        blocks.append((v,c,vals,vectors,labels))
    assert sorted(resonant) == [[0,3,3],[3,0,3],[3,3,0]]
    assert sum(item[1] for item in shell.values()) == 430
    return shell,blocks,resonant


def heat_channel(amplitude, noise, survival, phase_visibility):
    gain = 1+noise
    transmission = abs(amplitude)**2/gain
    p00 = 1/gain
    p10 = noise/gain**2
    p11 = (transmission+(1-transmission)*noise)/gain**2
    coherence = (1j*amplitude).real/gain**2
    return (survival*p00+(1-survival)*p10+p11
            +2*np.sqrt(survival)*coherence*phase_visibility)/4


def calculate():
    cfg = read(HERE/"inputs.json")
    dev = read(HERE/cfg["network"])
    spec = read(HERE/cfg["three_modes"])
    shell,blocks,resonant = lattice(dev)
    star = round(32/3,9)
    f0 = dev["f0_Hz"]
    fstar = f0*np.sqrt(32/3)
    keys = [k for k in sorted(shell) if shell[k][0] > 1e-12]
    frequencies = np.array([f0*np.sqrt(shell[k][2]) for k in keys])
    weights = np.array([shell[k][0] for k in keys])
    shell_index = {k:j+1 for j,k in enumerate(keys)}
    ia = shell_index[star]
    g = spec["swap_rate_Hz"]
    t = 1/(4*g)
    rates = g*np.sqrt(weights*frequencies/fstar)
    loss = 1/spec["common_population_lifetime_s"]
    decay = np.zeros(len(keys)+1)
    decay[0] = decay[ia] = loss
    generator = np.zeros((len(keys)+1,len(keys)+1))
    generator[0,1:] = generator[1:,0] = rates
    generator[1:,1:] = np.diag(frequencies-fstar)
    pole,vec = np.linalg.eig(-2j*np.pi*generator - np.diag(decay/2))
    u = (vec*np.exp(pole*t)) @ np.linalg.inv(vec)
    assert np.linalg.svd(u,compute_uv=False)[0] < 1+1e-10
    assert np.isclose(weights[ia-1],1)
    amp = u[ia,0]
    # Further diagnostic: charge-charge coupling of the same magnitude on one link.
    # The rotating and counter-rotating coefficients then have opposite signs.
    bare = generator + fstar*np.eye(len(decay))
    pairing = np.zeros_like(bare)
    pairing[0,1:] = pairing[1:,0] = -rates
    positive_margin = 1-np.sum((2*rates)**2/(frequencies*fstar))
    assert positive_margin > 0
    drift = np.block([[bare,pairing],[-pairing,-bare]])
    eig, basis = np.linalg.eig(-2j*np.pi*drift-np.diag(np.tile(decay/2,2)))
    local = (basis*np.exp(eig*t)) @ np.linalg.inv(basis)
    carrier = np.exp(2j*np.pi*fstar*t)
    direct, conjugate = carrier*local[ia,[0,len(decay)]]
    field_prob = np.abs(u[1:,0])**2
    ring = field_prob.sum()
    rows = []
    for temp in dev["temperatures_K"]:
        n = 1/np.expm1(dev["Planck_Js"]*frequencies/(temp*dev["Boltzmann_J_per_K"]))
        noise = n*np.abs(u[ia,1:])**2
        rows.append({"temperature_K":temp,"added_A_mean_quanta":float(noise.sum()),
                     "from_old_A":float(noise[ia-1]),
                     "from_427_other_modes":float(noise.sum()-noise[ia-1]),
                     "all_trial_Bell_fidelity":float(heat_channel(
                         amp,noise.sum(),np.exp(-loss*t),spec["relative_phase_visibility"]))})
    forces = []
    for alpha,beta in dev["candidate_alpha_beta"]:
        exact = 0.
        max_operator = 0.
        for v,c,vals,vectors,labels in blocks:
            deriv = c.T @ np.diag(2*v/12*(alpha+beta*(v-1))) @ c
            canonical = (vectors.T @ deriv @ vectors)/(2*(vals[:,None]*vals[None,:])**0.25)
            matrix = -canonical*f0*dev["Planck_Js"]*1e18/dev["length_unit_m"]
            max_operator = max(max_operator,np.linalg.norm(matrix,ord=2))
            spectral = np.array([u[shell_index[k],0]*vectors[2,i]/np.sqrt(shell[k][0])
                                 if k in shell_index else 0. for i,k in enumerate(labels)])
            exact += np.vdot(spectral,matrix@spectral).real
        nominal = -dev["Planck_Js"]*fstar*(alpha+3*beta)*1e18/(4*dev["length_unit_m"])
        other = ring - abs(amp)**2
        bound = max_operator*other
        assert abs(exact-nominal*abs(amp)**2) <= bound + 1e-12
        forces.append({"alpha_beta":[alpha,beta],"exact_delta_force_at_switch_off_aN":exact,
                       "target_alone_aN":nominal*abs(amp)**2,"residual_absolute_bound_aN":bound})
    # 108 z links: the longitudinal z-only component is invisible to all 430 modes.
    ix,iy,iz = np.indices((6,6,6))
    mask = (-1.)**(ix+iy) + (-1.)**iz
    transform = np.fft.fftn(mask)/216
    assert np.count_nonzero(mask) == 108 and np.count_nonzero(abs(transform)>1e-12)==2
    assert np.isclose(transform[3,3,0],1) and np.isclose(transform[0,0,3],1)
    return {"round":3698,"target_frequency_Hz":fstar,"resonant_cells":resonant,
            "distinct_squared_frequency_shells":len(shell),
            "minimum_off_target_detuning_Hz":min(abs(f0*np.sqrt(value[2])-fstar)
                                                  for k,value in shell.items() if k!=star),
            "instantaneous_exact_z_link_count":108,"active_bright_shells":len(keys),
            "input_local_aux_to_A_probability":abs(amp)**2,
            "transfer_amplitude_real_imag":[amp.real,amp.imag],
            "physical_charge_only_first_moment_diagnostic": {
                "relative_positive_kinetic_energy_schur_margin":positive_margin,
                "demodulated_direct_real_imag":[direct.real,direct.imag],
                "demodulated_conjugate_abs":abs(conjugate),
                "deviation_from_passive_complex_gain":abs(direct-amp),
                "one_fock_versus_vacuum_extra_A_population":abs(direct)**2+abs(conjugate)**2},
            "residual_probability_in_local_aux":abs(u[0,0])**2,
            "scattered_to_427":ring-abs(amp)**2,"lost_probability":1-ring-abs(u[0,0])**2,
            "thermal_and_partner":rows,"forces":forces}


def compare(actual, saved):
    if isinstance(actual,dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key],saved[key])
    elif isinstance(actual,list):
        assert len(actual) == len(saved)
        for left,right in zip(actual,saved):
            compare(left,right)
    else:
        np.testing.assert_allclose(actual,saved,rtol=2e-8,atol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        compare(result,read(HERE/"results.json"))
        print("3698 exact shell, sparse pickup, thermal transfer and force verified")
    else:
        print(json.dumps(result,indent=2))
