"""Test all physical pair insertions after the old bright and dark gaps split."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
PAIRS = list(itertools.combinations(range(6), 2))


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=5e-11)


def tensor_insert(pair):
    # Multiplying a true isometry by sqrt(2) leaves integer singlet coefficients.
    matrix = np.zeros((64,16), dtype=int)
    other = [i for i in range(6) if i not in pair]
    for lower, bits in enumerate(itertools.product(range(2), repeat=4)):
        for a, sign in ((0,1),(1,-1)):
            b = [0]*6
            b[pair[0]], b[pair[1]] = a, 1-a
            for slot, val in zip(other, bits):
                b[slot] = val
            row = sum(bit*2**(5-i) for i, bit in enumerate(b))
            matrix[row,lower] = sign
    return matrix


def spin_basis():
    singlet = np.array([0,1,-1,0])
    s = np.kron(singlet, singlet)
    v = s.reshape(2,2,2,2).transpose(0,2,1,3).flatten()
    a = (s@s)*v - (s@v)*s
    assert s@a == 0
    return s, a


def exact_classification(maps):
    b = maps[(0,1)]+maps[(4,5)]
    d = maps[(4,5)]-maps[(0,1)]
    s,a = spin_basis()
    columns = [[b@s,b@a],[d@a]]
    assert not np.any(d@s)
    for first, second in itertools.combinations(columns[0]+columns[1],2):
        assert first@second == 0
    def overlap(u, v, cols):
        return sum(F(int(u@k)*int(k@v),int(k@k)) for k in cols)
    groups = {}
    for pair, matrix in maps.items():
        u, v = matrix@s, matrix@a
        def unseen(i,j):
            return int(i@j) - sum(overlap(i,j,cols) for cols in columns)
        traces = [sum(overlap(i,i,cols)/int(i@i) for i in (u,v)) for cols in columns]
        tr = 2-sum(traces)
        det = (unseen(u,u)*unseen(v,v)-unseen(u,v)**2)/(int(u@u)*int(v@v))
        disc = tr*tr-4*det
        root = F(math.isqrt(disc.numerator),math.isqrt(disc.denominator))
        assert root**2 == disc
        signature = tuple(str(i) for i in [*traces,tr,(tr-root)/2,(tr+root)/2])
        groups.setdefault(signature,[]).append([i+1 for i in pair])
    return [{"traces_bright_dark_other":list(sig[:3]),"other_eigenvalues":list(sig[3:]),
             "pairs":rows} for sig,rows in groups.items()]


def cyclic_proof(maps, pair):
    # Act on exact computational-basis singlets, keeping the lower and upper
    # vectors in separate blocks. One cyclic vector and its rank-one projector
    # suffice to generate the full operator algebra on its orbit.
    _, a = spin_basis()
    seed = np.r_[a,np.zeros(64,dtype=int)]
    operators = {"B":maps[(0,1)]+maps[(4,5)],"D":maps[(4,5)]-maps[(0,1)],
                 "W":maps[pair]}
    basis = []
    words = []
    queue = [(seed, "I")]
    while queue:
        vec, word = queue.pop(0)
        r = vec.astype(object)
        for ortho in basis:
            r = r*int(ortho@ortho)-ortho*int(ortho@r)
            gcd = math.gcd(*(int(t) for t in r))
            if gcd:
                r = r//gcd
        if not np.any(r):
            continue
        basis.append(r)
        words.append(word)
        for key, op in operators.items():
            if np.any(vec[:16]):
                queue.append((np.r_[np.zeros(16,dtype=int),op@vec[:16]],key+" "+word))
            else:
                queue.append((np.r_[op.T@vec[16:],np.zeros(64,dtype=int)],key+"* "+word))
    return words


def thermal_kraus(u, prob):
    dim = len(prob)
    blocks = u.reshape(dim,7,dim,7)
    return [math.sqrt(p)*blocks[i,:,j,:] for j,p in enumerate(prob) for i in range(dim)]


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float,np.floating)):
        return round(float(x),11) or 0.
    return x


def run():
    exact = {k:tensor_insert(k) for k in PAIRS}
    groups = exact_classification(exact)
    old = runpy.run_path(str(HERE/CFG["old_contact"]))
    m2,frame,_,_,pb,pd,_,u,_,_ = old["physical_basis"]()
    ports = runpy.run_path(str(HERE/CFG["old_pairs"]))
    cfg = ports["IN"]
    spin = runpy.run_path(str(ports["HERE"]/cfg["spin_code"]))
    material = runpy.run_path(str(ports["HERE"]/cfg["pair_code"]))
    w = material["embed_pairs"](spin)
    rest = np.eye(5)-pb-pd
    for row in groups:
        for i,j in row["pairs"]:
            a = w[i-1,j-1]
            close([np.trace(a.T.conj()@p@a) for p in (pb,pd,rest)],
                  list(map(lambda t:float(F(t)),row["traces_bright_dark_other"])))
            close(np.linalg.eigvalsh(a.T.conj()@rest@a),
                  list(map(lambda t:float(F(t)),row["other_eigenvalues"])))
    dx,dy = 2*math.sqrt(m2+1/1.1**2),2*math.sqrt(m2+1)
    beta = math.log(5/2)/dy
    x,y = math.exp(-beta*dx),math.exp(-beta*dy)
    three = np.array([1,x,y])/(1+x+y)
    old_u = np.kron(frame.T,np.eye(7))@u@np.kron(frame,np.eye(7))
    k_old = thermal_kraus(old_u,three)
    hf = np.diag([0,dx])
    hb = np.zeros((7,7),complex)
    hb[2:,2:] = dx*(pb+rest)+dy*pd
    htotal = np.kron(hf,np.eye(7))+np.kron(np.eye(2),hb)
    sigma = np.eye(7,dtype=complex)
    sigma[2:,2:] = x*(pb+rest)+y*pd
    sigma /= np.trace(sigma)
    flat = sigma.reshape(-1,order="F")
    reset = np.outer(flat,np.eye(7).reshape(-1,order="F"))
    thermal = {}
    for pair in [(0,5),(1,4),(2,3)]:
        u_pair = material["contact"](w[pair],math.pi/2).reshape(7,2,7,2)
        u_pair = u_pair.transpose(1,0,3,2).reshape(14,14)
        close(u_pair@htotal,htotal@u_pair)
        kraus = k_old+thermal_kraus(u_pair,[1/(1+x),x/(1+x)])
        superop = sum(np.kron(k.conj(),k)/2 for k in kraus)
        close(superop@flat,flat)
        words = cyclic_proof(exact,pair)
        ev = np.sort(abs(np.linalg.eigvals(superop)))[::-1]
        bounds = {}
        for n in CFG["slots"]:
            diff = np.linalg.matrix_power(superop,n)-reset
            # On a pure initial boundary+partner the partner Schmidt rank <=7.
            # The output space is at most 49 dimensional.
            bounds[str(n)] = min(1.,7/2*np.linalg.norm(diff,2))
        thermal[str([i+1 for i in pair])] = {"exact_cyclic_dimension":len(words),
            "independent_words_rightmost_first":words,"second_eigenvalue_modulus":ev[1],
            "unit_eigenvalue_multiplicity_numerical":int(np.sum(abs(ev-1)<1e-8)),
            "worst_boundary_and_partner_trace_distance_upper_numerical":bounds}
    # Exact complete-port Ramsey interferometry. No shape-selecting pulse is supplied.
    selected = tuple(i-1 for i in CFG["extra_port"])
    port = w[selected]
    delta = dy-dx
    long_time = math.pi/delta
    def response(z,t,phi):
        prop = pb+np.exp(-1j*delta*t)*pd+np.exp(-1j*(z-dx)*t)*rest
        small = port.T.conj()@prop@port
        lower = (np.eye(2)+np.exp(1j*phi)*small)/2
        return np.linalg.norm(lower,"fro")**2/2
    def area(z1,z2):
        z6 = 2*x+y+math.exp(-beta*z1)+math.exp(-beta*z2)
        return 1+.5*z6/(2+z6)
    spectroscopy = []
    for z in (dx,dy,dx+2*delta):
        plus,minus = [response(z,long_time,phi) for phi in (0,math.pi)]
        contrast = plus-minus
        close(contrast,3/8+5/8*math.cos((z-dx)*long_time))
        spectroscopy.append({"unused_gap":z,"ramsey_plus":plus,"ramsey_minus":minus,
                             "difference":contrast,"area_ratio":area(z,z)})
    energy_bound = CFG["spectral_prior_max_abs_residual_gap"]
    deficit = CFG["ramsey_certified_real_deficit"]
    gap_err = energy_bound*math.acos(1-4*deficit)/math.pi
    pulse_g = CFG["strong_pulse_g_example"]
    # Duhamel: two pulses per probability, two phase runs per difference.
    drift_budget = 4*math.pi*energy_bound/(4*pulse_g)
    # Time-independent whole-port generator; compare its true interaction-picture
    # unitary with the resonant part, including both emission and absorption.
    weak = CFG["weak_spectrally_selected_example"]
    weak_port = w[tuple(i-1 for i in weak["pair"])]
    g = delta/weak["detuning_to_coupling"]
    theta = weak["resonant_pulse_area"]
    pulse_time = theta/g
    def vertex(mat):
        up = np.zeros((14,14),complex)
        up[2:7,7:9] = mat
        return up+up.conj().T
    def phase(mat,t):
        eig,vec = np.linalg.eigh(mat)
        return (vec*np.exp(-1j*t*eig))@vec.conj().T
    actual = phase(htotal,-pulse_time)@phase(htotal+g*vertex(weak_port),pulse_time)
    resonant = phase(vertex((pb+rest)@weak_port),theta)
    error = np.linalg.norm(actual-resonant,2)
    bound = (1+2*theta)*2*g/delta
    assert error < bound
    return clean({"exact_port_classes":groups,"tagged_full_contact_thermalization":thermal,
                 "q":.1,"gap_x":dx,"gap_y":dy,"beta":beta,
                 "new_heat_qubit_population":x/(1+x),
                 "conditional_three_level_supply_success":(1+x)/(1+x+y),
                 "stationary_six_probability":np.trace(sigma[2:,2:]).real,
                 "stationary_mean_radar_area_over_deformed_four":area(dx,dx),
                 "weak_frequency_selective_pulse":{"pair":weak["pair"],"coupling":g,
                     "hold_time":pulse_time,"operator_norm_error":error,
                     "operator_norm_upper_bound":bound},
                 "spectral_readout":{"long_dwell_time":long_time,"examples":spectroscopy,
                      "short_dwell_time":math.pi/energy_bound,
                      "certified_abs_gap_error":gap_err,"upper_due_to_two_pulses_both_phases":drift_budget,
                      "certified_area_ratio_interval":[area(dx+gap_err,dx+gap_err),
                                                      area(dx-gap_err,dx-gap_err)]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    target = HERE/"results.json"
    if args.check:
        frozen = json.loads(target.read_bytes())
        # The long weak pulse accumulates eigensolver phase roundoff. Keep the
        # scientific bound in run(), and compare this diagnostic at its stable precision.
        diagnostic = "operator_norm_error"
        observed = result["weak_frequency_selective_pulse"].pop(diagnostic)
        archived = frozen["weak_frequency_selective_pulse"].pop(diagnostic)
        if abs(observed - archived) > 2e-10 or result != frozen:
            raise AssertionError("Frozen numerical result differs")
        print("1855 PASS",hashlib.sha256(target.read_bytes()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
