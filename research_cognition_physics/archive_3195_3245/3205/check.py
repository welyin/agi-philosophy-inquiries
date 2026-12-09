"""Independent finite-Fock-space test of statistics and the inherited five-port ring."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD = json.loads((HERE/P["source"]).read_text(encoding="utf-8"))
OLD_RESULT = json.loads((HERE/P["source_results"]).read_text(encoding="utf-8"))


def move(state, i, j, fermionic):
    """Directed movement j -> i on separate hard-core orbitals in fixed Fock order."""
    if not (state >> j & 1) or state >> i & 1:
        return None, 0
    left, right = sorted([i,j])
    between = ((1<<right)-1) ^ ((1<<(left+1))-1)
    sign = -1 if fermionic and (between & state).bit_count()%2 else 1
    return state ^ (1<<i) ^ (1<<j), sign


def junction(fermionic):
    center = P["star_center"]
    j,k,l = P["star_legs"]
    phases = dict(zip([j,k,l], P["star_edge_phase_radians"]))
    def path(first,last):
        x=(1<<j)|(1<<l)
        value=1+0j
        for src,dst in [(first,center),(center,k),(last,center)]:
            x,sgn=move(x,dst,src,fermionic)
            assert x is not None
            edge_phase = phases[src] if dst==center else -phases[dst]
            value *= -1j*sgn*np.exp(1j*edge_phase)
        return x,value
    x,h1=path(j,l)
    y,h2=path(l,j)
    assert x==y==(1<<center)|(1<<k)
    angle = np.conj(h1)*h2
    assert np.isclose(abs(angle),1)
    return {"relative_sign":int(np.rint(angle.real)), "bright_port":round(abs(h1+h2)**2/4,10)}


@lru_cache(maxsize=None)
def ring_energy(number, q, k, fermion):
    N,gmod=P["N"],OLD["group_order"]
    states=[x for x in range(1<<N) if x.bit_count()==number]
    idx={s:i for i,s in enumerate(states)}
    h=np.zeros((len(states),len(states)),complex)
    phi=2*np.pi*q*k/gmod
    for ix,s in enumerate(states):
        for j in range(N):
            i=(j+1)%N
            t,sign=move(s,i,j,fermion)
            if t is None:
                continue
            entry=-OLD["nearest_neighbor_hopping"]*sign*(np.exp(1j*phi) if i==0 else 1)
            h[idx[t],ix]+=entry
            h[ix,idx[t]]+=entry.conjugate()
    exact=np.linalg.eigvalsh(h)[0]
    # Independent one-body result for hard-core balls after applying the parity boundary condition.
    twist=phi+(np.pi*(number-1) if not fermion else 0)
    one=-2*OLD["nearest_neighbor_hopping"]*np.cos((2*np.pi*np.arange(N)+twist)/N)
    assert abs(exact-sum(sorted(one)[:number]))<2e-10
    return exact


def compute():
    q=OLD["ports"]
    modulus=OLD["group_order"]
    assert sum(q)==0 and q==[-2]*3+[3]*2
    characters=[bits for bits in range(1<<modulus) if not bits&1 and
                all(((bits>>((a+b)%modulus))&1)==(((bits>>a)^(bits>>b))&1)
                    for a in range(modulus) for b in range(modulus))]
    assert len(characters)==2
    models={"all_fermionic_original":[True]*5,"bosonic_unit":[False]*5,
            "fermionic_unit":[bool(v%2) for v in q]}
    spectra={}
    for n in P["fillings"]:
        cases={}
        for name,fermion in models.items():
            e=np.array([sum(ring_energy(n,charge,k,p) for charge,p in zip(q,fermion)) for k in range(modulus)])
            e0=float(min(e))
            wins=np.flatnonzero(e-e0<1e-8).tolist()
            gap=float(min(x-e0 for x in e if x>e0+1e-8))
            if n%2:
                assert wins==[0]
            else:
                assert wins=={"all_fermionic_original":[2,10],"bosonic_unit":[0],"fermionic_unit":[6]}[name]
            cases[name]={"minimum_J":round(e0,9),"winning_k":wins,"next_sector_gap_J":round(gap,9),
                         "all_12_energies_J":[round(float(x),9) for x in e]}
        spectra[str(n)]=cases
    ref=OLD_RESULT["sector_spectra"]["8,2"]
    hold=spectra["2"]["all_fermionic_original"]
    assert ref["k"]==hold["winning_k"] and abs(ref["minimum_E_J"]-hold["minimum_J"])<1e-8
    expdec=0.5*P["calibrated_visibility"]*np.cos(P["relative_phase_error_bound_rad"])
    return {"round":3205,"additive_grading_masks_Z12":characters,
            "unit_boson_target_mismatches":len(q),"unit_fermion_target_mismatches":sum(v%2==0 for v in q),
            "unit_only_packet_parities":[sum(v)%2 for v in [models["bosonic_unit"],models["fermionic_unit"]]],
            "desired_packet_odd":sum(models["all_fermionic_original"])%2,
            "star":{"ordinary_hardcore":junction(False),"fermionic":junction(True),
                    "conditional_br1_lower_boson":round(float(.5+expdec),9),
                    "conditional_br1_upper_fermion":round(float(.5-expdec),9)},
            "five_species_ring":spectra}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    text=json.dumps(compute(),ensure_ascii=False,indent=2)+"\n"
    dest=HERE/"results.json"
    if args.check:
        assert dest.read_text(encoding="utf-8")==text
        print("3205 OK: Z12 gradings, two-history junction, and all ring sectors by exact diagonalization")
    else:
        dest.write_text(text,encoding="utf-8")

