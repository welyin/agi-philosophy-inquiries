"""Same-box production of a transverse two-light reference for a subsequent heavy carrier."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(value):
    return float(format(float(value), '.8g'))


def supply_model(light, heavy, steps, cfg, coupling):
    # Modes 0,1 are H. A tuple gives species (0=H, 1=L), y and z indices.
    modes = [(0, y, 0) for y in cfg['heavy_y']]
    modes += [(1, y, z) for y in cfg['light_y'] for z in cfg['light_z_indices']]
    energies = [math.sqrt((heavy, light)[species]**2 + (y*steps[1])**2 + (z*steps[2])**2)
                for species, y, z in modes]
    nh = len(cfg['heavy_y'])
    states = []
    for total in range(cfg['occupation_cap']+1):
        for particles in itertools.combinations_with_replacement(range(len(modes)), total):
            if sum(modes[i][1] for i in particles) or sum(modes[i][2] for i in particles):
                continue
            if sum(modes[i][0] for i in particles) % 2:
                continue
            number = Counter(particles)
            states.append(tuple(number[i] for i in range(len(modes))))
    idx = {state:i for i,state in enumerate(states)}
    def address(occupied):
        number = Counter(modes.index(mode) for mode in occupied)
        return idx[tuple(number[i] for i in range(len(modes)))]
    inc = address([(0,2,0),(0,-2,0)])
    ports = [address([(1,2*s,1),(1,-2*s,-1)]) for s in (-1,1)]
    volume = (2*math.pi)**3/math.prod(steps)
    terms = []
    for hi, li, lj in itertools.product(range(nh),range(nh,len(modes)),range(nh,len(modes))):
        ids = [hi,li,lj]
        for signs in itertools.product((-1,1),repeat=3):
            if any(sum(s*modes[i][axis] for i,s in zip(ids,signs)) for axis in (1,2)):
                continue
            ops = sorted(zip(signs,ids))  # normal-order monomial acts annihilation-first
            coeff = coupling / (2*math.sqrt(8*volume*energies[hi]*energies[li]*energies[lj]))
            terms.append((ops,coeff))
    diag = np.array(states) @ np.array(energies)
    v = np.zeros((len(states),len(states)))
    for k, state in enumerate(states):
        for ops, const in terms:
            n, weight = list(state), const
            for sign,i in ops:
                if sign < 0 and n[i] == 0:
                    break
                weight *= math.sqrt(n[i]+int(sign>0))
                n[i] += sign
            else:
                dest = idx.get(tuple(n))
                if dest is not None:
                    v[dest,k] += weight
    assert np.allclose(v,v.T,rtol=1e-14,atol=1e-18)
    delta = diag-diag[inc]
    for port in ports:
        allowed = np.flatnonzero(v[port,:]*v[:,inc])
        assert len(allowed)==4 and max(abs(delta[ports]))<1e-13
        element = sum(v[port,k]*v[k,inc]/(-delta[k]) for k in allowed)
        analytic = -(coupling**2/(4*energies[0]**2*volume))*(1/heavy**2+1/(heavy**2+16))
        assert abs(element-analytic)<1e-19
    h = np.diag(delta)+v
    spec, vec = np.linalg.eigh(h)
    # Build the actual y reflection on all Fock modes and all occupation states.
    mirror_mode = [modes.index((z,-y,q)) for z,y,q in modes]
    perm = [idx[tuple(s[k] for k in mirror_mode)] for s in states]
    assert perm[inc]==inc and perm[ports[0]]==ports[1]
    assert np.max(abs(h-h[np.ix_(perm,perm)]))<3e-14
    data = []
    for t in cfg['test_times']:
        amps = vec @ (np.exp(-1j*spec*t)*vec[inc,:])
        assert abs(np.vdot(amps,amps)-1)<1e-12
        a,b = amps[ports]
        assert abs(a-b)<1e-9
        accept = abs(a)**2+abs(b)**2
        rejected_other = sum(abs(amp)**2 for i,amp in enumerate(amps) if i not in (inc,*ports))
        assert abs(accept+rejected_other+abs(amps[inc])**2-1)<2e-12
        # Forward and reverse amplitudes coincide for this entire real flat pulse.
        rev = (vec[inc,:]*np.exp(-1j*spec*t)) @ vec[ports,:].T
        even = abs((rev[0]+rev[1])/math.sqrt(2))**2
        odd = abs((rev[0]-rev[1])/math.sqrt(2))**2
        assert abs(even-accept)<2e-13 and odd<1e-18
        data.append(dict(time=t,any_matched_LL=rounded(accept),one_mirror_port=rounded(abs(a)**2),
                         all_HH_double_pulse_even_return=rounded(accept*even),
                         exact_odd_return_from_reflection=0,
                         input_HH_remains=rounded(abs(amps[inc])**2),all_other=rounded(rejected_other),
                         normalized_even_reference=rounded(abs((a+b)/math.sqrt(2))**2/accept),
                         square_pulse_bare_energy_change=rounded(np.dot(abs(amps)**2,delta))))
    return dict(fock_dimension=len(states),stored_volume=rounded(volume),
                second_order_box_element=rounded(element),intermediate_paths_per_port=len(allowed),
                test_times=data),accept


def solid_angle_fraction(light, heavy, coupling, opening, lambda_):
    p = 2.
    e = math.hypot(heavy,p)
    q = math.sqrt(p*p+heavy*heavy-light*light)
    d = heavy*heavy+2*p*p
    rho = (2*p*q/d)**2
    def density(z):
        return (2*coupling**2/(d*(1-rho*z*z))-lambda_)**2
    def integrate(degree):
        nodes, weights = np.polynomial.legendre.leggauss(degree)
        total = np.dot(weights, density((1+nodes)/2))/2
        c = p/q
        coslo = math.cos(opening)
        cu = .5*((1-coslo)*nodes+1+coslo)
        az = np.arange(2*degree)*math.pi/degree
        cy = c*cu[:,None]+math.sqrt(1-c*c)*np.sqrt(1-cu*cu)[:,None]*np.cos(az)
        # Integrate in the positive-z hemisphere, the representative of each unordered pair.
        cones = (1-coslo)*np.dot(weights, np.mean(density(cy),axis=1))
        return cones/total
    value = integrate(64)
    assert abs(value-integrate(48))<1e-14
    invariant = 4*e*e
    per_sr = (q/p)*density(p/q)/(64*math.pi**2*invariant)
    return value,per_sr


def run():
    c = json.loads((HERE/'inputs.json').read_bytes())
    source = json.loads((HERE.parent/'../archive_1855_1892/1867/results.json').read_bytes())
    m = source['mass_benchmark']
    M = math.sqrt(m*m+3.)
    p,k,kap = 2.,math.sqrt(3),c['contact']
    steps = [*c['periodic_mode_steps'][:2],k]
    eh = math.hypot(M,p)
    assert abs(math.sqrt(m*m+k*k+p*p)-eh)<1e-14
    tree = kap**2*(1/M**2+1/(M**2+4*p*p))
    prep,b = supply_model(m,M,steps,c['supply'],kap)
    assert c['supply']['test_times'][-1]==c['supply']['reference_time']
    old = runpy.run_path(str(HERE.parent/'2152/check.py'))
    cut = c['single_parent']['cut']
    time = c['single_parent']['time']
    one,eta = old['compare_signs'](m,M,steps,cut,kap,time)
    open_f,center = solid_angle_fraction(m,M,kap,c['optional_open_angular_window']['half_angle_radians'],0)
    zero_f,center_zero = solid_angle_fraction(m,M,kap,c['optional_open_angular_window']['half_angle_radians'],tree)
    assert center>0 and center_zero<1e-32
    conditional = eta**2/2
    overall = b*conditional
    # On the successful carrier round trip and inverse loading, the two analyzer
    # ports of the reference give four by four Kraus maps on code times partner.
    ident = np.eye(2)
    z = np.diag([1.,-1.])
    bell = np.eye(2).flatten()/math.sqrt(2)
    corrected = []
    for wrong in (False,True):
        overlap = 0.
        success = 0.
        for flag,feed in enumerate((ident,z)):
            # An unobserved permanent copy of the source alignment resolves the signs.
            bs = np.eye(2) if wrong else np.ones((1,2))
            for record in bs:
                kr = math.sqrt(b)*eta/2*feed@np.diag(record*np.array([1.,(-1.)**flag]))
                state = np.kron(kr,ident)@bell
                overlap += abs(np.vdot(bell,state))**2
                success += np.vdot(state,state).real
        assert abs(success-overall)<1e-14
        corrected.append(rounded(overlap/success))
    return dict(mass_interval=source['enclosed']['outer_mass'],light=rounded(m),heavy=rounded(M),
                each_supplied_energy=rounded(eh),total_supplied_pair_energy=rounded(2*eh),
                matched_light_all_momentum_norm=rounded(math.hypot(p,k)),folded_cos_theta=rounded(p/math.hypot(p,k)),
                t_minus_m2_u_minus_m2=sorted([rounded(-M*M),rounded(-M*M-16)]),
                tree_amplitude=rounded(tree),optional_open_cones=dict(halfangle=.03,
                pure_cubic_fraction=rounded(open_f),contact_cancelled_centre_fraction=rounded(zero_f),
                centre_dsigma_per_unordered_sr=rounded(center)),
                same_box_supply=prep,new_volume_one_parent=one,
                all_three_ready_return=rounded(overall),return_given_supplied_reference=rounded(conditional),
                inverse_reference_analyzer_each_flag=rounded(overall/2),
                returned_Bell_fidelity_clean_or_sign_leak=corrected,
                independent_attempts_for_at_least_one_return_95pct=math.ceil(math.log(.05)/math.log1p(-overall)),
                scaling_branch_target_pair_minus_supplied_pair_at_mass_bounds=[
                    rounded(6*(1-mm**2)/(math.sqrt(mm**2+7)+math.sqrt(4*mm**2+4)))
                    for mm in source['enclosed']['outer_mass']],
                calibrated_one_pass_eta=rounded(eta))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    raw = (json.dumps(run(),indent=2,ensure_ascii=False)+'\n').encode()
    target = HERE/'results.json'
    if args.check:
        assert target.read_bytes()==raw,'2157 results differ'
    else:
        target.write_bytes(raw)
    print('2157 '+hashlib.sha256(raw).hexdigest()[:12])
