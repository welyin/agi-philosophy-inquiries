"""Two gauge-covariant fermion bridges. Units use J=hbar=1."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
L = D["N"]
TAU = 2 * math.pi
B = D["bridge_over_J"]
TIME = D["read_time_hbar_over_J"]
SITES = D["sites"]


def ring(k, q):
    h = np.zeros((L, L), dtype=complex)
    for j in range(L):
        h[(j + 1) % L, j] = -np.exp(1j * TAU * q * k / 12) if j == L - 1 else -1
    return h + h.conj().T


def occupied(k, q, n):
    _, v = np.linalg.eigh(ring(k, q))
    return v[:, :n] @ v[:, :n].conj().T


def setup(kind):
    par = D[kind]
    q = par["charge"]
    counts = [par["N_per_ring"]] if kind == "color" else par["highest_weight_counts"]
    return q, [[occupied(k, q, count) for count in counts] for k in (D["k_A"], D["k_B"])]


def bonds(q, r):
    m = np.zeros((L, L), dtype=complex)
    for site, link in zip(SITES, [0, r]):
        m[site, site] = np.exp(1j * TAU * q * link / 12)
    return m


def transfer_statistics(kind, r):
    q, occupation = setup(kind)
    arms = bonds(q, r)
    spin_count = len(occupation[0])
    a, b = [sum(row) / spin_count for row in occupation]
    forward = spin_count * np.trace(a @ arms.conj().T @ (np.eye(L)-b) @ arms).real
    backward = spin_count * np.trace(b @ arms @ (np.eye(L)-a) @ arms.conj().T).real
    # N_contact and its square are spin scalars on each triplet. Intra-ring
    # contact variance may therefore be taken at highest weight.
    var_d = 0.0
    for row in occupation:
        for filled in row:
            sub = filled[np.ix_(SITES, SITES)]
            var_d += np.trace(sub - sub @ sub).real
    s, c = math.sin(B*TIME), math.cos(B*TIME)
    var = s**4 * var_d + (s*c)**2 * (forward+backward)
    return np.array([forward, backward, var_d, var])


def color_gaussian(r, running):
    q, occ = setup("color")
    h = np.zeros((2*L, 2*L), dtype=complex)
    p = np.zeros_like(h)
    for i, k in enumerate((D["k_A"], D["k_B"])):
        sl = slice(i*L, (i+1)*L)
        if running:
            h[sl, sl] = ring(k, q)
        p[sl, sl] = occ[i][0]
    h[L:, :L] = -B * bonds(q, r)
    h[:L, L:] = h[L:, :L].conj().T
    vals, v = np.linalg.eigh(h)
    u = (v*np.exp(-1j*TIME*vals)) @ v.conj().T
    reduced = (u @ p @ u.conj().T)[:L, :L]
    return np.trace(reduced).real, np.trace(reduced - reduced @ reduced).real


def hop(bits, dest, src):
    if not (bits >> src) & 1 or (bits >> dest) & 1:
        return None
    middle = ((1 << max(src, dest)) - 1) ^ ((1 << (min(src, dest)+1)) - 1)
    return bits ^ (1 << dest) ^ (1 << src), (-1)**((bits & middle).bit_count())


def mobile_reference():
    # In the marker rest frame use the matter highest weight at total spin 1.
    prev = json.loads((HERE.parent / "3169/inputs.json").read_text(encoding="utf-8"))
    mr = prev["mobile_local_reference"]
    jm, exchange = mr["neutral_carrier_hopping_over_J"], mr["onsite_exchange_over_J"]
    states = [sum(1 << j for j in ups) | (1 << (down+L))
              for ups in combinations(range(L),3) for down in range(L)]
    idx = {b:i for i,b in enumerate(states)}
    dim = len(states)
    unwanted = np.zeros((dim, math.comb(L,4)))
    for col, sites in enumerate(combinations(range(L),4)):
        all_up = sum(1 << j for j in sites)
        for j in sites:
            bits, sign = hop(all_up, j+L, j)
            unwanted[idx[bits],col] = sign/2
    proj = np.eye(dim)-unwanted @ unwanted.T
    kinetic = np.zeros((dim,dim))
    trans = np.zeros_like(kinetic)
    for col,bits in enumerate(states):
        final, sign = 0, 1
        for off,num in [(0,3),(L,1)]:
            for j in range(L):
                if bits & (1 << (off+j)):
                    final |= 1 << (off+(j+1)%L)
                    if j == L-1:
                        sign *= (-1)**(num-1)
                move = hop(bits, off+(j+1)%L, off+j)
                if move:
                    kinetic[idx[move[0]],col] -= move[1]
        trans[idx[final],col] = sign
    onsite = np.array([-exchange * ((b & 1) - ((b>>L)&1)) for b in states])
    kin = kinetic + kinetic.T
    h = kin + jm*(2*np.eye(dim)-trans-trans.T) + (proj*onsite) @ proj + 40*(np.eye(dim)-proj)
    eig, vec = np.linalg.eigh(h)
    v = vec[:,0]
    assert np.linalg.norm(proj@v-v)<1e-10
    # The scalar nearest-neighbour one-body average per spin is -<Hkin>/(4L).
    g = -(v @ kin @ v)/(4*L)
    b2 = np.zeros(dim)
    for i,bits in enumerate(states):
        for j in range(L):
            count = sum((bits>>(off+(j+d)%L)) & 1 for off in [0,L] for d in [0,1])
            b2[i] += count**2/L
    vd = 2*(v**2 @ b2 - 1)
    return g, vd, eig[0]+mr["triplet_cost_over_J"], np.linalg.norm(h@v-eig[0]*v)


def rounded(value):
    return round(float(value), 11)


def minimum_separation(rows, keys):
    return min(max(abs(a[key]-b[key]) for key in keys) for j,a in enumerate(rows) for b in rows[:j])


def run():
    rows = []
    true_g, true_vd, true_energy, residue = mobile_reference()
    s, c = math.sin(B*TIME), math.cos(B*TIME)
    def weak_mobile_var(r):
        return s**4*true_vd + 2*(s*c)**2*(.75-4*true_g**2*math.cos(math.pi*r/2))
    for r in range(12):
        col, weak = [transfer_statistics(kind, r) for kind in ("color", "weak")]
        q = -2
        g = math.cos(math.pi/8)/4
        color_formula = 0.375-2*g*g*math.cos(TAU*q*r/12+math.pi/12)
        wg = (1+math.cos(math.pi/4))/8
        weak_formula = .75-4*wg*wg*math.cos(math.pi*r/2)
        assert abs(col[0]-color_formula) < 1e-12 and abs(weak[0]-weak_formula) < 1e-12
        assert max(abs(a[0]-a[1]) for a in [col, weak]) < 1e-12
        assert abs(col[3]-color_gaussian(r, False)[1]) < 1e-12
        mean, active = color_gaussian(r, True)
        rows.append({key:rounded(value) for key,value in {
            "r":r, "color_forward_coefficient":col[0], "weak_forward_coefficient":weak[0],
            "color_parked_variance":col[3], "weak_parked_variance":weak[3],
            "weak_shifted_parked_variance":transfer_statistics("weak",(r+1)%12)[3],
            "weak_mobile_variance":weak_mobile_var(r), "weak_mobile_shifted":weak_mobile_var(r+1),
            "color_running_mean":mean, "color_running_variance":active}.items()})
    cols = ["color_parked_variance","weak_parked_variance","weak_shifted_parked_variance"]
    sep = minimum_separation(rows, cols)
    mobile_sep = minimum_separation(rows,[cols[0],"weak_mobile_variance","weak_mobile_shifted"])
    assert mobile_sep > .0076 and residue < 2e-10
    assert sep > 0.001 and minimum_separation(rows, cols[:2]) < 1e-10
    assert len(set(row["color_parked_variance"] for row in rows)) == 6
    return {"round":3174,"rows":rows,"mobile_reference":{
            "weak_per_spin_G1":rounded(true_g),"var_D":rounded(true_vd),
            "ground_energy_minus_free_carrier_floor_over_J":round(float(true_energy),8),
            "minimum_12_vector_maxnorm":rounded(mobile_sep)},
            "minimum_distinguishable_12_vector_maxnorm":rounded(sep),
            "per_read_error_sufficient_strict_upper_bound":rounded(sep/2),
            "which_bridge_random_pi_variance_color":rounded(np.mean([rows[0][cols[0]],rows[3][cols[0]]])),
            "contact_number_difference_initial_variance":{k:rounded(transfer_statistics(k,0)[2]) for k in ["color","weak"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    found = run()
    target = HERE / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == found
        print("3174 OK: two real matter channels, 12 fluxes, finite counting window")
    else:
        target.write_text(json.dumps(found, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")

