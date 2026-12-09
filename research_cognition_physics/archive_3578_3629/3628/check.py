import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def converter_test(cfg):
    # A real balanced species converter acts on the whole two-mode Fock sector.
    from math import factorial
    states=[(a,n-a) for n in range(7) for a in range(n+1)]
    index={st:i for i,st in enumerate(states)}
    size=len(states)
    conv=np.zeros((size,size))
    pair_projectors=[]
    for mode in (0,1):
        pair=np.zeros((size,size))
        for i,st in enumerate(states):
            updated=list(st); updated[mode]+=2
            if tuple(updated) in index:
                j=index[tuple(updated)]
                pair[j,i]=pair[i,j]=np.sqrt(updated[mode]*(updated[mode]-1))/2
        pair_projectors.append(pair)
    # Expand (a^dag+b^dag)^u(-a^dag+b^dag)^v / sqrt(2^(u+v) u!v!).
    from math import comb
    for col,(u,v) in enumerate(states):
        for k in range(u+1):
            for l in range(v+1):
                a=k+l;b=u+v-a
                conv[index[(a,b)],col]+=comb(u,k)*comb(v,l)*(-1)**l*np.sqrt(
                    factorial(a)*factorial(b)/(2**(u+v)*factorial(u)*factorial(v)))
    np.testing.assert_allclose(conv.T@conv,np.eye(size),atol=1e-13)
    quarter=np.diag([1j**b for a,b in states])
    q=cfg["displacements"][0]
    out=[]
    for secondary in (1,-1,0):
        h=np.zeros_like(conv)
        for mode, beta in enumerate((cfg["log_impedance_slope"],secondary*cfg["log_impedance_slope"])):
            h+=np.exp(cfg["log_speed_slope"]*q)*(np.cosh(beta*q)*np.diag([st[mode]+.5 for st in states])
                                                  +np.sinh(beta*q)*pair_projectors[mode])
        real_error=np.linalg.norm(h@conv-conv@h,ord=2)
        phase_error=np.linalg.norm(h@quarter-quarter@h,ord=2)
        assert (real_error<1e-12)==(secondary==1)
        assert (phase_error<1e-12)==(secondary==0)
        out.append(dict(relative_slope=secondary,balanced_exchange_commutator=real_error,
                        B_quarter_turn_commutator=phase_error))
    return out


def compute(cfg):
    # Each Dirichlet string has two interior masses. Retain the exact even-number sectors.
    n_modes=4
    frequencies=np.tile(np.sqrt([1.,3.]),2)
    gap=cfg["pump_gap"]
    gamma=cfg["log_speed_slope"]
    beta=cfg["log_impedance_slope"]
    events=[]
    for signs in ([1,0],[1,1],[1,-1]):
        b=np.repeat(np.array(signs)*beta,2)
        for eps in cfg["displacements"]:
            coupling=eps*np.linalg.norm(b[::2])/np.sqrt(2)
            t=np.pi/(2*coupling)
            runs=[]
            for max_total in cfg["maximum_quanta"]:
                # Enumerate states with even occupations and bounded total excitation count.
                from itertools import product
                basis=[x for x in product(range(0,max_total+1,2),repeat=n_modes)
                       if sum(x)<=max_total]
                idx={x:i for i,x in enumerate(basis)}
                dim=len(basis)
                tp,tm=np.zeros((dim,dim)),np.zeros((dim,dim))
                number=np.array(basis)
                for mode,w in enumerate(frequencies):
                    diag=np.diag(w*(number[:,mode]+.5))
                    pair=np.zeros((dim,dim))
                    for k,occ in enumerate(basis):
                        target=list(occ)
                        target[mode]+=2
                        j=idx.get(tuple(target))
                        if j is not None:
                            pair[k,j]=pair[j,k]=w*np.sqrt(target[mode]*(target[mode]-1))/2
                    # For either clamped q, kinetic + potential = e^(gamma*q)[cosh(beta*q)H0+sinh(beta*q)pair].
                    for q,m in ((eps,tp),(-eps,tm)):
                        m+=np.exp(gamma*q)*(np.cosh(b[mode]*q)*diag+np.sinh(b[mode]*q)*pair)
                h=np.block([[(tp+tm)/2,(tp-tm)/2],[(tp-tm)/2,(tp+tm)/2+gap*np.eye(dim)]])
                energies,vectors=np.linalg.eigh(h)
                psi=vectors@(np.exp(-1j*energies*t)*vectors[dim,:])
                ground=psi[:dim]
                a=ground[idx[(2,0,0,0)]]
                c=ground[idx[(0,0,2,0)]]
                p_pair=abs(a)**2+abs(c)**2
                coherence=2*(a.conjugate()*c).real
                populations=abs(psi[:dim])**2+abs(psi[dim:])**2
                pumped=gap*(1-np.sum(abs(psi[dim:])**2))
                matter=np.sum(populations*(number@frequencies))
                initial=np.eye(1,2*dim,dim).ravel()
                delta=np.vdot(psi,h@psi).real-initial@h@initial
                np.testing.assert_allclose(delta,0,atol=2e-12)
                if signs[1]==0:
                    np.testing.assert_allclose(c,0,atol=2e-12)
                else:
                    np.testing.assert_allclose(coherence,signs[1]*p_pair,atol=1e-10)
                free_energies=np.r_[number@frequencies,number@frequencies+gap]+sum(frequencies)/2
                interaction=h-np.diag(free_energies)
                interaction_change=np.vdot(psi,interaction@psi).real-initial@interaction@initial
                np.testing.assert_allclose(matter+interaction_change,pumped,atol=1e-11)
                runs.append(dict(pair_probability=p_pair,A_pair=abs(a)**2,B_pair=abs(c)**2,
                                 bright_plus_probability=abs(a+c)**2/2,bright_minus_probability=abs(a-c)**2/2,
                                 partner_coherence=coherence,pump_energy_loss=pumped,bare_matter_gain=matter,
                                 interaction_gain=interaction_change,top_sector_population=populations[number.sum(axis=1)==max_total].sum()))
            for key in ("pair_probability","partner_coherence","pump_energy_loss","bare_matter_gain"):
                assert abs(runs[0][key]-runs[-1][key])<5e-6,(key,runs)
            assert runs[-1]["pair_probability"]>.95
            events.append(dict(B_relative_sign=signs[1],q_step=eps,time=t,forecast_pair=1.,
                               full_result=runs[-1],cutoff_shift=abs(runs[0]["pair_probability"]-runs[-1]["pair_probability"])))
    return dict(samples=events,converter_checks=converter_test(cfg))

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
