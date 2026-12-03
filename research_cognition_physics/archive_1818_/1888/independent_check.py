"""Read both heat flags and physical colour-reference contractions on one complete exchange."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def swap(dim):
    return np.eye(dim*dim).reshape(dim,dim,dim,dim).swapaxes(0,1).reshape(dim*dim,dim*dim)


def report():
    e=swap(2)
    col=swap(3)
    joint=np.kron(e,col)
    alt=np.kron(e,np.eye(9))
    old=json.loads((HERE.parent/"1882/results.json").read_bytes())
    pc,ph=(float(Fraction(old["preparation"][label])) for label in ["cold_population","hot_population"])
    heat=np.array([(1-pc)*(1-ph),(1-pc)*ph,pc*(1-ph),pc*ph])
    energies=np.diag([0,1,1,2])
    energy_obs=np.kron(energies,np.eye(9))
    phi=np.eye(3)/math.sqrt(3)
    # Input isometry: A unknown, B and T a genuine entangled pair.
    source=np.einsum("ar,bt->abtr",np.eye(3),phi).reshape(9,3,3)
    # As physical bras on A_out,T. The other eight outcomes are colour-labelled.
    omega=np.exp(2j*math.pi/3)
    x=np.roll(np.eye(3),1,axis=0)
    z=np.diag([1,omega,omega**2])
    bells=[np.linalg.matrix_power(x,i)@np.linalg.matrix_power(z,j)/math.sqrt(3)
           for i,j in itertools.product(range(3),repeat=2)]
    bra=(np.array(bells).conj()).reshape(9,9)
    assert np.allclose(bra@bra.conj().T,np.eye(9))
    answer=[]
    for factor in (1/6,1/4,1/3):
        theta=factor*math.pi
        t=math.sin(theta)**2
        for name,interaction in [("whole_carrier",joint),("energy_only",alt)]:
            unit=np.cos(theta)*np.eye(36)-1j*np.sin(theta)*interaction
            assert np.allclose(unit@energy_obs,energy_obs@unit)
            transition=unit.reshape(4,9,4,9)
            heat_change=joint_success=bell_positive_heat=bell_any_heat=0.
            unchanged_energy_success=0.
            bare_positive=bare_negative=0.
            for incoming,outgoing in itertools.product(range(4),repeat=2):
                action=transition[outgoing,:,incoming,:]
                colour=np.einsum("ij,jtr->itr",action,source).reshape(3,3,3,3)
                # Each contraction is a full 3-by-3 map from original A to receiver B.
                kraus=np.einsum("mat,abtr->mbr",bra.reshape(9,3,3),colour)
                succ=np.linalg.norm(kraus[0])**2/3
                assert np.allclose(kraus[0],np.eye(3)*kraus[0,0,0])
                for k in kraus:
                    assert np.allclose(k.conj().T@k,np.eye(3)*np.linalg.norm(k)**2/3)
                prob=np.linalg.norm(colour)**2/3
                if outgoing!=incoming:
                    heat_change+=heat[incoming]*prob
                    bell_any_heat+=heat[incoming]*succ
                    if outgoing==2 and incoming==1:
                        bare_positive+=heat[incoming]*prob
                        bell_positive_heat+=heat[incoming]*succ
                    if outgoing==1 and incoming==2:
                        bare_negative+=heat[incoming]*prob
                else:
                    unchanged_energy_success+=heat[incoming]*succ
                joint_success+=heat[incoming]*succ
            predicted=t+(1-t)/9 if name=="whole_carrier" else 1/9
            assert np.isclose(joint_success,predicted)
            assert np.isclose(heat_change,t*(heat[1]+heat[2]))
            expected_nonzero=1 if name=="whole_carrier" else 1/9
            assert np.isclose(bell_any_heat/heat_change,expected_nonzero)
            assert np.isclose(bell_positive_heat/bare_positive,expected_nonzero)
            answer.append({"theta_over_pi":factor,"model":name,"either_nonzero_heat":heat_change,
                "positive_negative_heat": [bare_positive,bare_negative],
                "old_pair_herald_all_inputs":joint_success,
                "old_pair_herald_given_nonzero_heat":bell_any_heat/heat_change,
                "old_pair_herald_given_zero_heat":unchanged_energy_success/(1-heat_change)})

    rho_energy=np.diag(heat)
    # Arbitrary input payload; trace(S (rho_A x I/3))=1/3 independently of rho_A.
    psi=np.array([1,1j,-2])/math.sqrt(6)
    initial=np.kron(rho_energy,np.kron(np.outer(psi,psi.conj()),np.eye(3)/3))
    analyse=np.cos(3*math.pi/4)*np.eye(36)-1j*np.sin(3*math.pi/4)*alt
    outputs=[]
    for interaction in (joint,alt):
        total=analyse@(np.eye(36)-1j*interaction)/math.sqrt(2)
        output=total@initial@total.conj().T
        outputs.append(float(np.trace(output[18:,18:]).real))
    assert np.allclose(outputs,[pc+(ph-pc)/3,pc])
    return rounded({"material_trials":answer,"before_reading_final_energy_analyser_cold_high":outputs,
        "cold_high_contrast_over_energy_only":outputs[0]-outputs[1],
        "receiver_alone_equal_energy_choi_at_half_exchange":.5+.5/9,
        "shared_colour_correction_outcomes_needed_for_unconditional_protocol":9})


def rounded(item):
    if isinstance(item,dict):
        return {k:rounded(v) for k,v in item.items()}
    if isinstance(item,list):
        return [rounded(v) for v in item]
    if isinstance(item,(float,np.floating)):
        return round(float(item),11)
    return item


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=report()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=json.loads(path.read_bytes()):
            raise SystemExit("Recorded thermal and colour tests differ")
        print("1888 independent",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
