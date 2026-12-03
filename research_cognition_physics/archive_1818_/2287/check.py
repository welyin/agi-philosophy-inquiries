"""A four-site trimer boundary translation with its original charge and partner."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-12,rtol=0)


def num(x):
    return round(float(x),12)+0.


def sign(perm):
    return (-1)**sum(a>b for i,a in enumerate(perm) for b in perm[i+1:])


def indexed_swap(a,b):
    return np.eye(81).reshape(3,3,3,3,81).swapaxes(a,b).reshape(81,81)


def prepare():
    birth = json.loads((HERE/CFG["source"]).read_bytes())
    pair = json.loads((HERE/CFG["original_ternary"]).read_bytes())
    assert birth["direct_root"]["blanks"] == 19
    supply = Fraction(birth["direct_root"]["all_eight_pages"])
    prob = Fraction(pair["local_count_outcomes"]["1"]["probability"])
    eps = np.zeros((3,3,3))
    for word in permutations(range(3)):
        eps[word] = sign(word)/np.sqrt(6)
    close(np.linalg.norm(eps),1)
    word_rate = abs(eps[tuple(CFG["template_word"])])**2
    close(word_rate,1/6)
    num_templates = CFG["number_of_templates"]
    total = supply*prob**num_templates/6
    return eps, {"root_blanks":19+num_templates*(1+15),"root_ready":str(supply),
                 "all_three_specified_packet_pairs":str(prob**num_templates),
                 "template_filter_given_three_adjusted_words":"1/6",
                 "full_loaded_tree_and_template_with_parked_rack":str(total),
                 "retain_both_trimers_instead_from_three_mixed_packets":"1/27"}


def boundaries(eps):
    basis = np.eye(3)
    L = np.einsum("ai,bcd->abcdi",basis,eps).reshape(81,3)
    R = np.einsum("abc,di->abcdi",eps,basis).reshape(81,3)
    close(R.T@L,basis/3)
    embeddings = [L.reshape(3,3,3,3,3).swapaxes(0,p).reshape(81,3) for p in range(4)]
    u,sv,_ = np.linalg.svd(np.column_stack(embeddings),full_matrices=False)
    space = u[:,sv>1e-8]
    assert space.shape==(81,9)
    Kleft = sum(indexed_swap(a,b) for a,b in [(0,1),(1,2),(0,2)])
    Kright = sum(indexed_swap(a,b) for a,b in [(1,2),(2,3),(1,3)])
    close((Kleft+3*(R@R.T))@space,0)
    close((Kright+3*(L@L.T))@space,0)
    energy,states = np.linalg.eigh(Kleft+Kright)
    fixed_slot_shift = indexed_swap(2,3)@indexed_swap(1,2)@indexed_swap(0,1)
    close(fixed_slot_shift@L,R)
    half_turn = indexed_swap(0,2)@indexed_swap(1,3)
    close(half_turn@fixed_slot_shift.T,fixed_slot_shift)
    close(indexed_swap(0,1)@R,-R)
    rows = []
    for angle in CFG["spectral_times_over_pi"]:
        t = np.pi*angle
        out = (states*np.exp(-1j*t*energy))@states.T@L
        close(out,np.exp(3j*t)*(np.cos(t)*L+1j*np.sin(t)*R))
        accept_amplitude = R.T@out
        p = np.sin(t)**2+np.cos(t)**2/9
        close(accept_amplitude.conj().T@accept_amplitude,p*basis)
        row = {"gt_over_pi_hbar":angle,"new_trimer":num(p)}
        for d in (2,3):
            state = out[:,:d].T.reshape(d,3,3,3,3)/np.sqrt(d)
            # Contraction with Bell on reference and actual site 3, keeping the first three sites.
            bell = sum(state[r,:,:,:,r] for r in range(d))/np.sqrt(d)
            bell_yes = abs(np.vdot(eps,bell))**2
            bell_all = np.linalg.norm(bell)**2
            close(bell_all,np.sin(t)**2+np.cos(t)**2/(3*d))
            close(bell_yes,p)
            row[f"input_dim_{d}"]={"terminal_Bell":num(bell_all),
                                   "trimer_no_and_Bell":num(bell_all-bell_yes),
                                   "trimer_yes_and_Bell":num(bell_yes)}
        rows.append(row)
    return {"closed_colour_multiplicity_times_carrier_dimension":int(space.shape[1]),
            "initial_into_final_projection":"1/9","joint_readouts":rows}


def pump(step):
    move = runpy.run_path(str(HERE/CFG["rack_transfer"]))["move"]
    contact = runpy.run_path(str(HERE/CFG["edge_gate"]))["next_state"]
    top = json.loads((HERE/CFG["thermal_ladder"]).read_bytes())["battery_top"]
    heights = CFG["stations_low_high"]
    charge = {}
    empty = (-1,)*3
    def run(words):
        racks = [tuple(1 if j==i else -1 for j in range(3)) for i in words]+[empty]
        orig = tuple(racks)
        levels = {}
        seen = []
        for k in range(4):
            recipient_site = (3 - k*step)%4
            sender_site = (recipient_site-step)%4
            sender = sender_site
            recipient = 4 if k==0 else recipient_site
            assert racks[recipient] == empty and sum(racks[sender])==-1
            up = heights[sender_site]<heights[recipient_site]
            lo,hi = (sender,recipient) if up else (recipient,sender)
            init = (racks[lo],racks[hi],CFG["initial_field"],CFG["initial_bank_level"])
            final, _ = move(init,[0,1,2],contact,top)
            assert final[:2] == (init[1],init[0])
            racks[lo],racks[hi] = final[:2]
            edge = (sender_site,recipient_site) if up else (recipient_site,sender_site)
            levels[edge] = final[2:]
            seen.append((lo,hi,edge))
        # Return to the same four registered slots with the local station-3 switch.
        racks[3],racks[4] = racks[4],racks[3]
        expected = tuple(orig[(j-step)%4] for j in range(4))+(empty,)
        assert tuple(racks) == expected
        end = dict(levels)
        racks[3],racks[4] = racks[4],racks[3]
        for lo,hi,edge in reversed(seen):
            before,_ = move((racks[lo],racks[hi],*levels[edge]),[2,1,0],contact,top)
            racks[lo],racks[hi] = before[:2]
            assert before[2:] == (CFG["initial_field"], CFG["initial_bank_level"])
        assert tuple(racks)==orig
        return end
    for words in product(range(3),repeat=4):
        result = run(words)
        if not charge:
            charge = result
        assert charge == result
    meter = tuple(CFG["phase_meter_edge_low_high"])
    read = charge[meter][0]
    phase = np.pi*CFG["phase_over_pi"]
    z = -np.exp(1j*read*phase)  # the trimer exchange multiplies its state by -1
    return {"all_input_words":81,"terminal_flux_bank_by_low_high":{
        f"{a}->{b}":list(x) for (a,b),x in sorted(charge.items())},
        "total_field_gain_w": sum(e**2//4 for e,_ in charge.values()),
        "total_bank_spend_w":sum(CFG["initial_bank_level"]-l for _,l in charge.values()),
        "edge_03_flux":read,"signed_probe_X_plus":num((1+z.real)/2),
        "signed_probe_Y_plus":num((1+z.imag)/2)}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    eps,material = prepare()
    routings = {str(step):pump(step) for step in (-1,1)}
    assert [routings[str(k)]["edge_03_flux"] for k in (-1,1)]==[2,-2]
    ans = {"source":material,"fixed_slot_boundaries":boundaries(eps),"two_pump_directions":routings,
           "fixed_slots_signed_probe":{"X_plus":0,"Y_plus":.5}}
    raw=(json.dumps(ans,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("Trimer boundary results changed")
    else:
        target.write_bytes(raw)
    print("2287",sha256(raw).hexdigest()[:12])
