"""One pulse on two identical fermions; verify both transfers and the seed control."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
PAIRS = list(itertools.combinations(range(4), 2))
ID3 = np.eye(3, dtype=complex)
ID4 = np.eye(4, dtype=complex)
SOURCE = np.eye(6)[:, [PAIRS.index((j, 3)) for j in range(3)]]
DUAL = np.eye(6)[:, [PAIRS.index(x) for x in [(1, 2), (0, 2), (0, 1)]]] @ np.diag([1, -1, 1])


def actual_toffoli():
    sys.path.insert(0, str((HERE / CONFIG["native_seed_module"]).resolve().parent))
    import seed_router_logical_computation as seed
    import quantum_recursive_ports as native
    f0, f1 = np.eye(2)[:,[0]], np.eye(2)[:,[1]]
    old = np.kron(f0, np.kron(native.V@native.READY, native.BASIS[:,[0]]))
    children = np.kron(f1, np.kron(native.READY,native.READY)@native.ENCODE)
    assert np.allclose(native.ROUTER@old, children)
    assert np.allclose(native.ROUTER.T@children, old)
    seed.compute_gate()  # Verifies both true scatterings, the restored parent and eight input columns.
    return seed.target_gate()


def permute_pair(pair, perm):
    a, b = (perm[j] for j in pair)
    return tuple(sorted([a, b])), 1 if a < b else -1


def encoder(m, toff):
    w = np.zeros((6,6))
    for col, pair in enumerate(PAIRS):
        # Copy n1, CZ(m,t), uncopy. The physical mode exchange signs are separate.
        t = int(1 in pair)
        phase = (-1)**(m*t)
        t ^= int(1 in pair)
        r = int(0 in pair) ^ int(1 in pair)
        def third_bit():
            idx = m*4 + r*2 + t
            return int(np.argmax(toff[:,idx])) % 2
        t = third_bit()
        if t:
            pair, sign = permute_pair(pair, CONFIG["odd_address_permutation"])
            phase *= sign
        t ^= m
        if t:
            pair, sign = permute_pair(pair, CONFIG["even_address_permutation"])
            phase *= sign
        t ^= m
        t = third_bit()
        r ^= int(0 in pair) ^ int(1 in pair)
        assert r == t == 0
        w[PAIRS.index(pair),col] = phase
    assert np.allclose(w.T @ w, np.eye(6))
    assert np.allclose(w @ SOURCE, DUAL if m else SOURCE)
    return w


def swap(x,a,b):
    return b if x==a else a if x==b else x


def cargo_loading():
    # All basis configurations, including the full old C input, new four modes and two flags.
    states = list(itertools.product(range(3), PAIRS, range(2), range(2)))
    place = {s:i for i,s in enumerate(states)}
    gate = np.zeros((len(states), len(states)))
    for idx, (i,pair,l,h) in enumerate(states):
        l ^= int(i == 1)
        h ^= int(i == 2)
        phase = 1
        for flag, j in [(l,1),(h,2)]:
            if flag:
                i = swap(i,0,j)
                perm = [swap(k,0,j) for k in range(4)]
                pair, sign = permute_pair(pair, perm)
                phase *= sign
        l ^= int(1 in pair)
        h ^= int(2 in pair)
        gate[place[i,pair,l,h],idx] = phase
    assert np.allclose(gate.T @ gate, np.eye(len(states)))
    inp = np.eye(len(states))[:,[place[i,(0,3),0,0] for i in range(3)]]
    out = np.eye(len(states))[:,[place[0,(i,3),0,0] for i in range(3)]]
    assert np.allclose(gate@inp,out) and np.allclose(gate.T@out,inp)
    return gate, inp


def exterior(u):
    return np.array([[u[a,c]*u[b,d]-u[a,d]*u[b,c] for c,d in PAIRS] for a,b in PAIRS])


def synthesized_swap_checks():
    # B sends (|a>-|b>)/sqrt(2) to |a>. H CNOT(occupancy->control) H
    # induces minus if control=1 and that mode is occupied.
    had = np.array([[1,1],[1,-1]])/math.sqrt(2)
    for a,b in PAIRS:
        mix = ID4.copy()
        mix[np.ix_([a,b],[a,b])] = np.array([[1,-1],[1,1]])/math.sqrt(2)
        swap4 = ID4[:, [swap(k,a,b) for k in range(4)]]
        for basis, mixer, perm in [([(j,) for j in range(4)],mix,swap4),
                                   (PAIRS,exterior(mix),exterior(swap4))]:
            d = len(basis)
            proj = np.diag([int(a in w) for w in basis])
            xor = np.kron(np.eye(2),np.eye(d)-proj) + np.kron([[0,1],[1,0]],proj)
            local = np.kron(had,np.eye(d))
            change = np.kron(np.eye(2),mixer)
            actual = change.conj().T@local@xor@local@change
            ideal = np.block([[np.eye(d),np.zeros((d,d))],[np.zeros((d,d)),perm]])
            assert np.allclose(actual,ideal)


def lifted_generator(h):
    # Apply c_a^dagger c_b to each ordered two-particle Fock word.
    out = np.zeros((6,6),complex)
    for k,pair in enumerate(PAIRS):
        for j,b in enumerate(pair):
            other = pair[1-j]
            for a in range(4):
                if other != a:
                    dest = tuple(sorted((a,other)))
                    out[PAIRS.index(dest),k] += (-1)**(j+int(a>other))*h[a,b]
    return out


def unitary(h):
    eig, vec = np.linalg.eigh(h)
    return (vec*np.exp(-1j*eig))@vec.conjugate().T


def physical_contact():
    h = np.zeros((4,4),complex)
    for (i,j),theta,phi in zip([(0,1),(1,2),(0,2)],CONFIG["example_mixing_angles"],CONFIG["example_mixing_phases"]):
        h[i,j] = theta*np.exp(1j*phi)
        h[j,i] = h[i,j].conjugate()
    u = unitary(h)
    actual = unitary(lifted_generator(h))
    assert np.allclose(actual,exterior(u))
    return u[:3,:3], actual


def local_Bell_bound(sigma):
    p = sigma.diagonal().real
    matched = sum(p[3*i+i] for i in range(3))
    leakage = sum(p[3*i+j] for i in range(3) for j in range(3) if i!=j)
    scores = []
    for i,j in itertools.combinations(range(3),2):
        t = np.zeros((3,3))
        t[i,j] = t[j,i] = 1
        scores.append(float(np.trace(sigma@np.kron(t,t)).real))
    phi = np.eye(3).reshape(-1)/math.sqrt(3)
    F = (phi.conj()@sigma@phi).real
    proxy = (matched + sum(scores))/3
    assert abs(F-proxy) <= leakage/3 + 1e-13
    return [round(x,12) for x in scores], round(float(leakage),12)


def joint(w0,w1,loader,native,actual):
    sectors = []
    for w in [w0,w1]:
        block = np.kron(ID3,np.kron(w.T@actual@w,np.eye(4)))
        all_back = loader.T@block@loader@native
        logical = native.T@all_back
        assert np.allclose(native@logical,all_back)  # no leftover particles/flags in other words
        sectors.append(logical)
    return sectors


def calculate():
    gate = actual_toffoli()
    synthesized_swap_checks()
    w0, w1 = encoder(0,gate), encoder(1,gate)
    loader, native = cargo_loading()
    u, actual = physical_contact()
    positive, negative = joint(w0,w1,loader,native,actual)
    assert np.allclose(positive,u) and np.allclose(negative,u.conjugate())
    err = CONFIG["independent_macro_error_example"]
    # 16 controlled matter swaps + 20 material occupancy XORs + 4 Toffoli
    # + 2 neutral CZ + 4 neutral CNOT + the one tested Fock-sector pulse.
    counts = dict(matter_swaps=16,occupancy_xor=20,seed_toffoli=4,neutral_cz=2,neutral_cnot=4,unknown_pulse=1)
    delta = sum(counts.values())*err
    elementary = dict(occupancy_xor=36,balanced_material_mixers=32,neutral_H=32,
                      seed_toffoli=4,neutral_cz=2,neutral_cnot=4,unknown_pulse=1)
    fine_delta = sum(elementary.values())*err
    trace = []
    for phase in [0.,2*math.pi/3]:
        one = np.diag([np.exp(1j*phase)]*3+[1.])
        base = exterior(one)
        for collision in (False,True):
            interaction = np.eye(6)
            if collision:
                interaction[PAIRS.index((0,1)),PAIRS.index((0,1))] = -1
            pos,neg = joint(w0,w1,loader,native,interaction@base)
            # |+> times a qutrit Bell input, projector |+> and the original qutrit Bell.
            mplus = (pos+neg)/2
            joint_bell = abs(np.trace(mplus)/3)**2
            line = np.sum(abs(mplus)**2,axis=0)
            psi = mplus.reshape(9)/math.sqrt(3)
            scores, leakage = local_Bell_bound(np.outer(psi,psi.conjugate()))
            trace.append(dict(center_exponent=int(phase>0),pair_phase_pi=collision,
                              Xplus_by_input=[round(float(v),12) for v in line],
                              real_joint_T_01_02_12=scores, address_mismatch=leakage,
                              Xplus_and_original_Bell=round(float(joint_bell),12)))
    assert np.allclose([t["Xplus_and_original_Bell"] for t in trace],[1,4/9,1/4,7/36])
    assert np.allclose(trace[3]["Xplus_by_input"],[.25,.25,.75])
    assert np.allclose(trace[0]["real_joint_T_01_02_12"],[2/3]*3)
    assert np.allclose(trace[1]["real_joint_T_01_02_12"],[2/3,0,0])
    # Nonmatching words saturate either sign of the local-readout ambiguity.
    for sign in (1,-1):
        psi = (np.eye(9)[:,1] + sign*np.eye(9)[:,3])/math.sqrt(2)
        scores, leakage = local_Bell_bound(np.outer(psi,psi))
        assert scores == [float(sign),0.,0.] and leakage == 1.
    # With any one-body action the two-occupied-active projection has rank at most 2.
    pair_projector = DUAL@DUAL.T
    for theta in [0.,.39,math.pi/2]:
        move = ID4.copy()
        move[np.ix_([2,3],[2,3])] = [[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]]
        singular = np.linalg.svd(pair_projector@exterior(move)@SOURCE,compute_uv=False)
        assert np.allclose(singular,[abs(math.sin(theta))]*2+[0])
    p_root = len(CONFIG["fixed_packet"]["accepted_marker_positions"])/2**CONFIG["fixed_packet"]["same_root_pairs"]
    return {"ready_root_probability_for_test_pair":p_root,
            "seed_preparation":{"emitted_pairs":4,"forward_births":12,"merges":4,"net_active_C":8,"peak_extra_blanks":9},
            "bus_source":"one existing C packet, then return to its same named slots",
            "same_two_fermions_after_return":["0","s"],"ordinary_query_slots":1,
            "macro_counts_complete_business_including_loading_and_return":counts,
            "elementary_counts_when_all_controlled_matter_swaps_synthesized":elementary,
            "birth_scatterings_for_four_native_Toffolis":8,
            "native_output_columns_including_orientation":6,
            "extra_one_body_only_worst_success":0,"extra_one_body_only_optimal_mean_output_sector":round(2/3,12),
            "center_and_interaction_holdouts":trace,"ideal_preparation_included_joint_at_identity":[p_root,round(p_root*4/9,12)],
            "bound_on_returned_half_trace_distance_at_supplied_macro_errors":round(delta,12),
            "bound_if_same_error_allowed_per_elementary_unit":round(fine_delta,12),
            "ideal_vs_competitor_at_identity_with_macro_error":[round(1-delta,12),round(4/9+delta,12)]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    text = json.dumps(calculate(),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    target = HERE / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == json.loads(text)
    else:
        target.write_text(text,encoding="utf-8")
    print("2187 single encounter PASS",hashlib.sha256(text.encode()).hexdigest()[:12])
