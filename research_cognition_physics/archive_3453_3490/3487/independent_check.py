"""Shear of registered real bonds: full finite filled sea and one tagged fermion."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_bytes())[-1]["root"]
AXES = (16, 16, 4)
CELL = list(itertools.product(range(2), repeat=3))
PARITY = np.diag([(-1)**sum(x) for x in CELL])
ANGLE = BASE["angle"]
A, B = 2*math.cos(ANGLE), -2*math.sin(ANGLE)
DD = BASE["internal_ratio"]*(math.cos(ANGLE)+math.sin(ANGLE))
INTERNAL = DD*(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))
MASSES = np.linalg.eigvalsh(INTERNAL)
TARGET = (2, 2, 0)


def kinetic_edges(indices):
    operators = []
    for axis, length in enumerate(AXES):
        boundary_phase = np.exp(4j*np.pi*indices[axis]/length)
        forward = np.zeros((8,8), complex)
        for i, r in enumerate(CELL):
            neighbour = list(r)
            neighbour[axis] ^= 1
            forward[i,CELL.index(tuple(neighbour))] = boundary_phase if r[axis] else 1
        eta = np.diag([(-1)**sum(r[:axis]) for r in CELL])
        for steps in (1, 3):
            s = np.linalg.matrix_power(forward, steps)
            operators.append(eta @ (s-s.conj().T)/(2j))
    return np.array(operators)


def amplitudes(strain, gammas, derivative=False):
    values = []
    for axis in (1,-1,0):
        length = math.exp(axis*strain)
        for bare,gamma in zip((A,B),gammas):
            value = bare*math.exp(-gamma*(length-1))
            if derivative:
                value *= -gamma*axis*length
            values.append(value)
    return np.array(values)


def hamiltonian(edges, m, strain, gammas):
    return np.tensordot(amplitudes(strain,gammas),edges,axes=1)+m*PARITY


def force(edges,strain,gammas):
    return -np.tensordot(amplitudes(strain,gammas,True),edges,axes=1)


def propagate(e, v, time):
    return (v*np.exp(-1j*time*e))@v.conj().T


def recoil(gammas, kindex, mass, width):
    edges = kinetic_edges(kindex)
    h = hamiltonian(edges,mass,0,gammas)
    energy, v = np.linalg.eigh(h)
    tag = v[:,energy>0]
    x,w = np.polynomial.hermite.hermgauss(24)
    def av(matrix):
        return np.trace(tag.conj().T@matrix@tag).real/tag.shape[1]
    actual = sum(weight*av(force(edges,math.sqrt(2)*width*z,gammas)) for z,weight in zip(x,w))/math.sqrt(math.pi)
    zero = av(force(edges,0,gammas))
    e_tag = energy[-1]
    k = 2*np.pi*np.array(kindex)/AXES
    f = A*np.sin(k)+B*np.sin(3*k)
    df = A*np.cos(k)+3*B*np.cos(3*k)
    geom = (k[0]*f[0]*df[0]-k[1]*f[1]*df[1])/e_tag
    assert abs((np.linalg.eigvalsh(hamiltonian(edges,mass,-1e-5,gammas))[-1]
                -np.linalg.eigvalsh(hamiltonian(edges,mass,1e-5,gammas))[-1])/(2e-5)-zero)<5e-9
    return dict(index=kindex, mass=mass, source_tag_force_sharp=zero, tag_mean_pdot=actual,
                geometric_diagonal=geom)


def sample(gammas, offset=.003, width=.01):
    energies = [math.hypot(m, math.sqrt(2)*(A+B)/math.sqrt(2)) for m in MASSES[2:]]
    times = [np.pi/(2*energies[0]),np.pi/energies[0]]
    sea_log=np.zeros(len(times),complex)
    force_mean = 0.
    total_noise = 0.
    tag_rows = []
    for indices in itertools.product(*(range(-n//4,n//4) for n in AXES)):
        edges = kinetic_edges(indices)
        force_matrix=force(edges,0,gammas)
        for mi, mass in enumerate(MASSES):
            e,v=np.linalg.eigh(hamiltonian(edges,mass,0,gammas))
            valence, conduction = v[:,e<0], v[:,e>0]
            force_mean += np.trace(valence.conj().T@force_matrix@valence).real
            mixing = conduction.conj().T@force_matrix@valence
            total_noise += np.linalg.norm(mixing)**2
            tag_here = indices==TARGET and mi>=2
            if tag_here:
                blocked = np.linalg.norm(mixing)**2/conduction.shape[1]
                w=(gammas[0]*A+gammas[1]*B)/math.sqrt(2)
                assert abs(blocked-2*w*w)<1e-11
                assert np.linalg.norm(conduction.conj().T@force_matrix@conduction)<1e-12
                tag_result=dict(mass=mass, pair_line=e[-1]-e[0], blocked_weight=blocked, windows=[])
            plus = np.linalg.eigh(hamiltonian(edges,mass,offset,gammas))
            minus = np.linalg.eigh(hamiltonian(edges,mass,-offset,gammas))
            for ti,time in enumerate(times):
                overlap = propagate(*minus,time).conj().T @ propagate(*plus,time)
                occupied = valence.conj().T@overlap@valence
                empty_tag = np.linalg.det(occupied)
                sea_log[ti] += np.log(empty_tag)
                if tag_here:
                    full_tag=0j
                    for col in conduction.T:
                        filled=np.column_stack([valence,col])
                        full_tag+=np.linalg.det(filled.conj().T@overlap@filled)/conduction.shape[1]
                    change=full_tag/empty_tag
                    expected=2*offset**2*blocked*(math.sin(e[-1]*time)/e[-1])**2
                    tag_result["windows"].append(dict(time=time, tagged_over_sea_contrast=abs(change),
                                                      ratio_phase=np.angle(change), leading_log_gain=expected))
            if tag_here:
                tag_rows.append(tag_result)
    sea=np.exp(sea_log)
    assert abs(force_mean)<2e-10
    for row in tag_rows:
        for read,full in zip(row["windows"],sea):
            read["sea_contrast"]=abs(full)
            read["tagged_contrast"]=abs(full)*read["tagged_over_sea_contrast"]
            assert abs(math.log(read["tagged_over_sea_contrast"])-read["leading_log_gain"])<1e-8
    return dict(gamma=list(gammas), sites=math.prod(AXES), occupied=2*math.prod(AXES),
                sea_force=force_mean, sea_force_variance=total_noise, half_strain=offset,
                initial_rms_strain=width, tag_records=tag_rows,
                mechanical=[recoil(gammas,ind,mass,width) for ind in [(2,0,0),TARGET,(-4,0,0)] for mass in MASSES[2:]])


def solve():
    shared=(A+3*B)/(A+9*B)
    matched=np.linalg.solve([[A,3*B],[A,27*B]], [A+3*B,3*(A+27*B)])
    return dict(shape=[A,B], box=AXES, schemes=[sample((shared,3*shared)), sample(matched)])


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-7,abs_tol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=solve()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(data,json.loads(path.read_bytes()))
        print("3487 independent OK: full sea shear echo, blocked particle-hole clock and quantum handle recoil")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
