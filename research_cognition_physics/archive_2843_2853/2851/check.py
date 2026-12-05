"""Test a physically occupied three-fermion receiver and its finite source register."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
READ = lambda name: json.loads((HERE / name).read_text(encoding="utf-8-sig"))
EYE = np.eye(3, dtype=complex)


def epsilon():
    state = np.zeros((3,3,3))
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[a]>perm[b] for a,b in itertools.combinations(range(3),2))
        state[perm] = (-1)**inversions/math.sqrt(6)
    return state.ravel()


def global_casimir(count):
    generators = []
    for i,j in itertools.combinations(range(3),2):
        x = np.zeros((3,3),dtype=complex)
        x[i,j] = x[j,i] = .5
        y = np.zeros_like(x)
        y[i,j],y[j,i] = -.5j,.5j
        generators.extend([x,y])
    generators.extend([np.diag([1,-1,0])/2, np.diag([1,1,-2])/(2*math.sqrt(3))])
    c = np.zeros((27,27),dtype=complex)
    for t in generators:
        total = np.zeros_like(c)
        for site in range(count):
            op = [EYE]*3
            op[site] = t
            total += np.kron(np.kron(op[0],op[1]),op[2])
        c += total@total
    return c


def test_color(kappa):
    e=epsilon()
    expected = (0,4/3,4/3,0)
    for k,val in enumerate(expected):
        assert np.linalg.norm(global_casimir(k)@e-val*e) < 1e-13
    spec,vec=np.linalg.eigh(global_casimir(3))
    rounded, mult=np.unique(np.round(spec).astype(int),return_counts=True)
    assert list(rounded)==[0,3,6] and list(mult)==[1,16,10]
    tau=math.tau/(3*3*kappa)
    pointer_zero=(vec*np.mean(np.exp(-1j*kappa*spec[None,:]*tau*np.arange(3)[:,None]),axis=0))@vec.conj().T
    assert np.linalg.norm(pointer_zero-np.outer(e,e),ord=2)<2e-14
    # The boundary input need not be a singlet by itself. It may have external partners.
    wrong=np.zeros(27)
    wrong[0]=1
    partner=np.column_stack((e,wrong))/math.sqrt(2)
    answer=pointer_zero@partner
    assert math.isclose(np.linalg.norm(answer)**2,.5) and np.linalg.norm(answer[:,1])<1e-13
    return list(map(int,mult)),tau


def parity_below(mask, i):
    return (mask & ((1<<i)-1)).bit_count()%2


def transfer(state, source, target, slot, link):
    # Fermionic one-body operator c†_target U c_source in a fixed global mode order.
    out={}
    for mask,amp in state.items():
        for c in range(3):
            s=9*source+3*slot+c
            if not (mask>>s)&1:
                continue
            partial=mask^(1<<s)
            for d in range(3):
                t=9*target+3*slot+d
                if (partial>>t)&1:
                    continue
                key=partial|(1<<t)
                sign=(-1)**(parity_below(mask,s)+parity_below(partial,t))
                out[key]=out.get(key,0j)+amp*sign*link[d,c]
    return out


def baryon(site):
    e=epsilon().reshape(3,3,3)
    return {sum(1<<(9*site+3*j+c) for j,c in enumerate(p)):e[p]
            for p in itertools.permutations(range(3))}


def state_error(left,right):
    return math.sqrt(sum(abs(left.get(k,0)-right.get(k,0))**2 for k in left.keys()|right.keys()))


def test_car():
    rng=np.random.default_rng(2851)
    links=[]
    for _ in range(2):
        raw=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        u=np.linalg.qr(raw)[0]
        u[:,0]/=np.linalg.det(u)
        links.append(u)
    for conjugate in (False, True):
        paths=[u.conj() if conjugate else u for u in links]
        state=baryon(0)
        for s,t,path in ((0,1,paths[0]),(1,2,paths[1])):
            for j in range(3):
                state=transfer(state,s,t,j,path)
            assert state_error(state,baryon(t))<1e-13
        for s,t,path in ((2,1,paths[1]),(1,0,paths[0])):
            for j in reversed(range(3)):
                state=transfer(state,s,t,j,path.conj().T)
        assert state_error(state,baryon(0))<1e-13
    # A distinguishable path leaves the color singlet with overlap tr(W)/3.
    omega=np.exp(1j*math.tau/3)
    e=epsilon()
    assert abs(e@(np.kron(np.kron(np.diag([1,omega,omega**2]),EYE),EYE)@e))<1e-14


def test_spin(J):
    swap=np.eye(4)[[0,2,1,3]]
    sing=np.array([0,1,-1,0])/math.sqrt(2)
    # Offset the singlet to zero. A neutral two-level clock sees a pi phase in the triplet.
    gap,states=np.linalg.eigh(J*(np.eye(4)+swap)/2)
    phase=states@np.diag(np.exp(-1j*gap*math.pi/J))@states.T
    pointer=(np.eye(4)+phase)/2
    assert np.linalg.norm(pointer-np.outer(sing,sing))<1e-14


def scenarios(q,p):
    b,k,em=p["bind"],p["kappa"],p["lambda"]
    flux=[sum(q[:m]) for m in range(4)]
    C=[0,4/3,4/3,0]
    x_y=[k*C[m]+em*flux[m]**2-b*math.comb(m,2) for m in range(4)]
    y_z=[k*C[m]+em*flux[m]**2+b*m*(3-m) for m in range(4)]
    shell=[round(e/p["unit"]) for e in x_y]
    assert all(abs(e-r*p["unit"])<1e-14 for e,r in zip(x_y,shell))
    bank=[p["margin"]-r for r in shell]
    assert min(bank)>=0 and max(shell)-min(shell)<p["margin"]
    # Source after a known occupied transfer shifts by -E_final; transparent return restores all slots.
    shift=-shell[-1]
    overlap=max(0.,1-abs(shift)/p["N"])
    assert 0<overlap<=1
    gap=[2*b+4*k/3+em*v*v for v in q]
    bare=[4*k/3+em*v*v for v in q]
    probe=p["probe_g"]
    off=4*probe**2/((2*b)**2+4*probe**2)
    # In the unbiased-for-endpoints double trap, third-order perturbation has six energy denominators.
    def intermediate(items):
        n=sum(q[j] for j in items)
        return 2*b+4*k/3+em*n*(n-sum(q))
    cubic=sum(1/(intermediate([perm[0]])*intermediate(perm[:2]))
              for perm in itertools.permutations(range(3)))
    return dict(em_flux_units=flux,xy_energy_GeV=x_y,yz_change_from_y_GeV=y_z,
                source_work_ticks_during_xy=[-r for r in shell],terminal_yz_flux=flux[-1],
                ground_guard_escape_GeV=gap,unbound_control_guard_escape_GeV=bare,
                detuned_probe_probability_upper=off,coherent_work_overlap=overlap,
                equal_vacuum_occupied_partner_fidelity_after_tracing_work=(1+overlap)/2,
                passive_trimer_cubic_coefficient_GeV_minus2=cubic,
                passive_leading_half_period_year=math.pi*p["hbar_GeV_s"]/(2*cubic*p["g"]**3*31557600))


def calc():
    p=READ("inputs.json")
    mult,tau=test_color(p["kappa"])
    test_car()
    test_spin(p["Jspin"])
    all_cases={s:scenarios(q,p) for s,q in p["flavor_codes"].items()}
    for s in ["uud","udd"]:
        assert all_cases[s]["xy_energy_GeV"]==all_cases["anti_"+s]["xy_energy_GeV"]
    return dict(color_multiplicities_1_8plus8_10=mult,color_pointer_time_GeV_inverse=tau,
                spin_pointer_time_GeV_inverse=math.pi/p["Jspin"],ideal_fixed_identity_success=1.,
                ideal_purified_singlet_octet_test_acceptance=.5,
                three_hop_duration_seconds=3*math.pi*p["hbar_GeV_s"]/(2*p["g"]),
                all_sectors=all_cases)


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=calc()
    if args.check:
        assert compare(results,READ("results.json"))
        print("2851 PASS")
    else:
        (HERE/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

