"""Rebuild the source, coherent loading, charged handoff, and closed-path comparison."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def original(key):
    return runpy.run_path(str(HERE / CFG[key]))


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2e-12)


def rounded(x):
    return round(float(x), 12) + 0.


def source():
    tree = original("source_tree")
    raw = original("original_birth")
    birth, _ = raw["original"]()
    signs = np.linalg.eigh(raw["Y"])[1]
    rules = json.loads((HERE / CFG["roles"]).read_bytes())
    assert rules["children"][3] == [3, 0]
    assert rules["charge"] == [0, 0, 1, 1] and rules["clock"] == [0, 1, 0, 1]
    six = original("six_spin")["physical_basis"]()
    locs, root_columns, rows = {}, [], {}
    selected = CFG["extend_C"]
    for root in (1, 0):
        leaves, birth_phase = tree["tree"](root)
        extended = []
        for name, role, bit in leaves:
            if name in selected:
                assert role == 3
                pair = np.kron(signs[:,bit], signs[:,1-bit])
                phase = np.vdot(pair, birth @ signs[:,bit])
                close(birth @ signs[:,bit], phase * pair)
                birth_phase *= phase
                extended.extend(((name+"L", 3, bit), (name+"R", 0, 1-bit)))
            else:
                extended.append((name, role, bit))
        assert len(extended) == 18
        if root == 1:
            for name, role in (("neutral", 0), ("charged", 3)):
                halves = [[a for a,r,s in extended if r == role and s == b] for b in (1,0)]
                assert list(map(len, halves)) == [3,3]
                locs[name] = halves
        levels = {a: b for a,_,b in extended}
        neutral_order = [a for partners in zip(*locs["neutral"]) for a in partners]
        row = int("".join(str(1-levels[a]) for a in neutral_order), 2)
        neutral_vector = six[row].conj()
        if root == 1:
            expected = np.array([1/np.sqrt(8), *([1/np.sqrt(24)]*3), 0])
        close(neutral_vector, expected * (1 if root == 1 else -1))
        charged = np.zeros((8,8), complex)
        for word in range(8):
            amp = birth_phase
            for i,(l,h) in enumerate(zip(*locs["charged"])):
                assert levels[h] == 1-levels[l]
                amp *= (1 if (word >> i) & 1 == levels[l] else -1j)/np.sqrt(2)
            charged[word,7-word] = amp
        cols = [1<<i for i in range(3)]
        one = charged[np.ix_(cols,[7-i for i in cols])]
        close(one, one[0,0]*np.eye(3))
        active = set(neutral_order + sum(locs["charged"], []))
        spectator = "".join(str(b) for a,_,b in extended if a not in active)
        assert len(spectator) == 6
        rows[str(root)] = spectator
        root_columns.append((neutral_vector[:,None,None]*one).reshape(-1))
    close(abs(np.vdot(*root_columns)), 3/32)
    close([np.vdot(v,v) for v in root_columns], [3/32]*2)
    assert rows["0"] != rows["1"]
    # Concentrate the known normalized singlet projection into E_C, then make sss.
    y = 2*expected.astype(complex)
    for donor, angle in ((1,np.pi/4), (2,np.arctan(1/np.sqrt(2)))):
        y[[3,donor]] = np.array([[np.cos(angle),np.sin(angle)],
                                  [-np.sin(angle),np.cos(angle)]]) @ y[[3,donor]]
    y[3] *= 1j
    y[[0,3]] = np.array([[1,-1j],[-1j,1]]) @ y[[0,3]]/np.sqrt(2)
    close(y, [1,0,0,0,0])
    phase = np.vdot(root_columns[0],root_columns[1])/(3/32)
    return {"total_blanks":17, "neutral_pairs_by_sign":locs["neutral"],
            "charged_racks_by_sign":locs["charged"], "spectator_words":rows,
            "relative_root_phase_in_original_eigenvectors":[rounded(phase.real),rounded(phase.imag)],
            "six_O_singlet_sector":"1/4", "one_C_orientation":"3/8",
            "joint_per_root":"3/32", "three_pair_projectors_instead":"3/64"}


def port_swap(dim):
    # Neutral labels first, occupied C address second. A single product-sector
    # phase, calibrated once, is routed to each requested pair of addresses.
    eye = np.eye(dim)
    gate = np.eye(dim*dim)
    pulses = 0
    for a in range(dim):
        for b in range(a+1,dim):
            had = eye.copy()
            had[np.ix_([a,b],[a,b])] = np.array([[1,1],[1,-1]])/np.sqrt(2)
            for control_is_neutral in (True,False,True):
                mixer = np.kron(eye,had) if control_is_neutral else np.kron(had,eye)
                negative_position = dim*a+b if control_is_neutral else dim*b+a
                phase = np.eye(dim*dim)
                phase[negative_position,negative_position] = -1
                gate = mixer @ phase @ mixer @ gate
                pulses += 1
    swap = np.eye(dim*dim).reshape(dim,dim,dim*dim).swapaxes(0,1).reshape(dim*dim,dim*dim)
    close(gate,swap)
    return gate,pulses


def direct_root():
    tree = original("source_tree")
    raw = original("original_birth")
    birth, _ = raw["original"]()
    signs = np.linalg.eigh(raw["Y"])[1]
    roles = json.loads((HERE/CFG["roles"]).read_bytes())["children"]
    physical = original("six_spin")["physical_basis"]()
    phases, frames = [], []
    for root in (1,0):
        leaves, amplitude = tree["tree"](root)
        full, new_c = [], []
        for name, role, bit in leaves:
            if role != 2:
                full.append((name,role,bit))
                continue
            assert roles[2] == [3,1] and roles[3] == [3,0]
            for _ in range(2):
                pair = np.kron(signs[:,bit],signs[:,1-bit])
                extra = np.vdot(pair,birth @ signs[:,bit])
                close(birth @ signs[:,bit],extra*pair)
                amplitude *= extra
            full.extend(((name+"R",1,1-bit),(name+"LL",3,bit),(name+"LR",0,1-bit)))
            new_c.append(name+"LL")
        assert len(full) == 20
        if root == 1:
            def pairs(role):
                return list(zip(*[[a for a,r,b in full if r==role and b==s] for s in (1,0)]))
            o_pairs,a_pairs = pairs(0),pairs(1)
            assert len(o_pairs) == len(a_pairs) == 3
            spare = sorted(new_c,key=lambda a: next(-b for n,r,b in full if n==a))
        bits = {a:b for a,r,b in full}
        charge_pair = tuple(bits[a] for a in spare)
        assert charge_pair == (root,1-root)
        for a,b in a_pairs+o_pairs:
            assert (bits[a],bits[b]) == (root,1-root)
        idx = int("".join(str(1-bits[a]) for pair in o_pairs for a in pair),2)
        v = physical[idx].conj()
        close(np.linalg.norm(v),.5)
        if root == 1:
            pure_o = 2*v
        # Actual pulse and w=1 amplitude, dropping only the original tree phase
        field, old_phase, _ = tree["prepared_leaf_pairs"](root)
        selected = tree["block"](field,1)/old_phase
        close(selected,selected[0,0]*np.eye(3))
        amplitude *= np.vdot(pure_o,v)*np.sqrt(3)*selected[0,0]
        phases.append(amplitude)
    gate, pulse_count = port_swap(2)
    actual_bell = np.zeros((2,2,2,2), complex)  # receipt sum is incoherent
    for page in range(8):
        k = np.diag([phases[0], phases[1]*(-1)**page.bit_count()])/np.sqrt(8)
        close(k.conj().T@k,3/256*np.eye(2))
        # These are relative phase corrections on one material C port.
        fix = np.diag([1,k[0,0]/k[1,1]])
        corrected = fix@k
        close(corrected,corrected[0,0]*np.eye(2))
        incoming = np.einsum("rn,p->rpn",corrected/np.sqrt(2),[1,0])
        after = np.einsum("ijpn,rpn->rij",gate.reshape(2,2,2,2),incoming)
        close(after[:,:,1],0)
        vec = after[:,:,0]
        actual_bell += np.einsum("ij,kl->ijkl",vec,vec.conj())
        factor = fix[1,1]
        frames.append([rounded(factor.real),rounded(factor.imag)])
    close(actual_bell,np.einsum("ij,kl->ijkl",np.eye(2),np.eye(2))*3/64)
    return {"blanks":19, "spare_real_C_dual_rail":spare, "sacrificed_A_pairs":a_pairs,
            "six_neutral_O_pairs":o_pairs, "accepted_each_parity_receipt":"3/256",
            "all_eight_pages":"3/32", "address_phase_frames_in_native_convention":frames,
            "extra_cross_phases_to_load_root":pulse_count, "conditional_old_partner":1}


def local_swap():
    eye = np.eye(3)
    gate,pulses = port_swap(3)
    # Indices are reference, neutral, low charge, high charge. Both pairs are real.
    initial = np.einsum("ri,jk->rijk",eye,eye)/3
    after_local = np.einsum("uvij,rijk->ruvk",gate.reshape(3,3,3,3),initial)
    after_edge = after_local.swapaxes(2,3)
    close(after_edge,np.einsum("rh,nl->rnlh",eye,eye)/3)
    eta = CFG["per_contact_phase_error"]
    return {"cross_phase_uses":pulses, "two_original_pairs_after_handoff":True,
            "partner_fidelity_under_measure_and_prepare_at_most":"1/3",
            "trace_distance_allowance_if_only_cross_phases_err":rounded(2*pulses*np.sin(eta/2))}


def transfer():
    route = original("scan")["move"]
    contact = original("charge_edge")["next_state"]
    top = json.loads((HERE / CFG["edge_budget"]).read_bytes())["battery_top"]
    n = CFG["initial_flux"]
    order = CFG["scan_order"]
    count, examples, first_flux = [], [], []
    for stock in range(top+1):
        exact, herald = 0, 0
        for i in range(3):
            for j in range(3):
                lo = tuple(1 if k==i else -1 for k in range(3))
                hi = tuple(-1 if k==j else 1 for k in range(3))
                state = lo,hi,n,stock
                out, history = route(state,order,contact,top)
                back,_ = route(out,order[::-1],contact,top)
                assert back == state
                good = out == (hi,lo,n-2,stock)
                coarse = sum(out[1]) == -1
                exact += int(good)
                herald += int(coarse)
                if coarse and not good:
                    examples.append([stock,i+1,j+1, list(out[1]), *out[2:]])
                if stock == CFG["ready_ladder"]:
                    first_flux.append(history[0][0])
                    assert good
        count.append([exact,herald])
    assert count == [[7,8],[7,8],[9,9],[9,9],[9,9]]
    odds = Fraction(*CFG["bank_ratio"])
    stock_good = sum(odds**k for k in (2,3,4))/sum(odds**k for k in range(5))
    joint_fidelity = sum(Fraction(first_flux.count(t),9)**2 for t in set(first_flux))
    assert joint_fidelity == Fraction(11,27)
    return {"correct_and_terminal_Q_correct_out_of_nine_by_bank":count,
            "coarse_Q_false_deliveries":[dict(zip(("initial_bank","plus_address","hole_address",
                    "arriving_rack","final_flux","final_bank"),r)) for r in examples],
            "midwindow_flux_grid":np.reshape(first_flux,(3,3)).tolist(),
            "full_two_partners_after_archiving_first_flux":str(joint_fidelity),
            "field_energy_gain_in_w":1,"high_material_gain_in_w":-1,"bank_net_in_w":0,
            "prequalified_bank_fraction":str(stock_good),
            "unconditional_raw_root_and_bank":str(Fraction(3,32)*stock_good)}


def center():
    bits = np.array([[(1 if i & (1<<j) else -1) for j in range(3)] for i in range(8)])
    target = np.exp(1j*np.pi/3*(bits @ np.array(CFG["center_weights"])))
    omega = np.exp(2j*np.pi/3)
    close(target[bits.sum(1)==-1],omega)
    close(target[bits.sum(1)==1],omega.conjugate())
    close(target*np.exp(2j*np.pi/3*bits.sum(1)), np.ones(8))
    rows = []
    for v in CFG["field_probe_angles_over_pi"]:
        phi = np.pi*v
        actual = abs(np.mean(target*np.exp(1j*phi*bits.sum(1))))**2
        predicted = np.cos(phi+np.pi/3)**6
        close(actual,predicted)
        rows.append({"uniform_angle_over_pi":v,"combined_return":rounded(actual),
                     "uniform_only":rounded(np.cos(phi)**6)})
    close([r["combined_return"] for r in rows],[1/64,0,27/64,1])
    return {"physical_C_echo_without_charge_selection":rows,
            "bare_neutral_v_vs_E_return":rounded(abs((1+omega)/2)**2),
            "fixed_three_slots_relative_phase_period_over_pi":1}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = {"source":source(),"direct_root":direct_root(),"binding":local_swap(),
            "edge":transfer(),"center":center()}
    encoded = (json.dumps(data,indent=2,ensure_ascii=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes()!=encoded:
            raise SystemExit("Round 2284 results changed")
    else:
        path.write_bytes(encoded)
    print("2284", hashlib.sha256(encoded).hexdigest()[:12])
