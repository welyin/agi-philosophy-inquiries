"""Exact finite-window residuals, real cycle dressing and a three-cell unitary."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def window(M):
    pos = np.arange(-M, M+1)
    # Each allowed column has support at its central site and its two neighbors.
    columns = np.array([2*(pos==j).astype(float)-(pos==j-1)-(pos==j+1)
                        for j in range(1-M,M)]).T
    target = (pos==1).astype(float)-(pos==0)
    assert np.linalg.matrix_rank(columns)==2*M-1
    np.testing.assert_allclose(pos@columns,0)
    np.testing.assert_allclose(np.ones(len(pos))@columns,0)
    sum2 = int(pos@pos)
    e2 = pos/sum2
    einf = np.sign(pos)/(M*(M+1))
    for error in (e2,einf):
        solution = np.linalg.lstsq(columns,target-error,rcond=None)[0]
        np.testing.assert_allclose(columns@solution+error,target,atol=2e-13)
        assert abs(pos@error-1)<1e-12 and abs(error.sum())<1e-12
    least_squares = np.linalg.lstsq(columns,target,rcond=None)[0]
    np.testing.assert_allclose(target-columns@least_squares,e2,atol=2e-13)
    return {"field_sites":2*M-1,"total_checked_curvature_sites":2*M+1,
            "minimum_sup_error":1/(M*(M+1)),"minimum_l2_error":1/np.sqrt(sum2),
            "min_squared_residual":1/sum2,"dipole_deficit":1}


def ring(N):
    eye=np.eye(N)
    lap=2*eye-np.roll(eye,1,axis=0)-np.roll(eye,-1,axis=0)
    target=eye[1]-eye[0]
    h=np.linalg.pinv(lap,hermitian=True)@target
    slope=h-np.roll(h,1)
    expected=np.full(N,-1/N)
    expected[1]+=1
    np.testing.assert_allclose(lap@h,target,atol=1e-12)
    np.testing.assert_allclose(slope,expected,atol=1e-12)
    return {"near_bond_change":1-1/N,"all_other_bond_changes":-1/N,
            "integer_height_dipole_remainder":int(np.arange(N)@target)%N}


def coherent(d):
    states=list(itertools.product(range(2),repeat=3))
    left,right=states.index((0,0,1)),states.index((1,1,0))
    occupations=np.array([d["source_initial"],d["source_final"]])
    fields=np.array([d["field_initial"],d["field_final"]])
    cost=d["field_cost_per_s_squared"]
    unit=d["source_energy_unit"]
    lap=np.array([[2,-1,0],[-1,2,-1],[0,-1,2]])
    initial_load=occupations[0]*unit+np.array([0,cost,0])
    constraints=[]
    energies=[]
    for cargo,geom,battery in states:
        load=(unit*occupations[cargo]+cost*fields[geom]**2
              + np.array([0,battery*cost,0]))
        constraints.append(lap@fields[geom]-(load-initial_load)/unit)
        energies.append(load.sum())
    constraints=np.array(constraints)
    exchange=np.zeros((8,8))
    exchange[left,right]=exchange[right,left]=1
    for col in [*constraints.T,energies]:
        diagonal=np.diag(col)
        np.testing.assert_allclose(exchange@diagonal,diagonal@exchange)
    np.testing.assert_allclose(constraints[[left,right]],0)
    # Two internal payload states and a two-state spectator retained in the encoding.
    phi=np.array([1,1j,2-1j,-1],complex)
    phi/=np.linalg.norm(phi)
    source=np.zeros((8,4),complex)
    source[left]=phi
    for theta in d["angles_radians"]:
        step=np.eye(8)+(np.cos(theta)-1)*(exchange@exchange)-1j*np.sin(theta)*exchange
        np.testing.assert_allclose(step.conj().T@step,np.eye(8),atol=1e-14)
        out=step@source
        np.testing.assert_allclose(out.conj().T@out,source.conj().T@source,atol=1e-14)
        np.testing.assert_allclose(out[right],-1j*np.sin(theta)*phi,atol=1e-14)
        for col in constraints.T:
            np.testing.assert_allclose(np.diag(col)@out,0,atol=1e-14)
    return {"initial_local_energy":energies[left],"final_local_energy":energies[right],
            "source_occupation_change":(occupations[1]-occupations[0]).tolist(),
            "field_shift":(fields[1]-fields[0]).tolist(),
            "preserves_constraint_on_all_states":True,
            "unitary_preserves_encoded_payload_and_reference":True}


def run(cfg):
    return {"round":3063,"open_windows":{str(M):window(M) for M in cfg["field_half_windows_M"]},
            "cycles":{str(N):ring(N) for N in cfg["rings"]},
            "coherent_counterflow":coherent(cfg["controlled_example"]),"new_axioms":0}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if verify:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Frozen results differ")
        print("3063 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
