"""Joint chiral electric and mechanical spectroscopy with an interacting, recoiling partner."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def oscillators(cutoff):
    basis = [row for row in itertools.product(range(cutoff+1), repeat=4) if sum(row)<=cutoff]
    index = {state:i for i,state in enumerate(basis)}
    ops = np.zeros((4,len(basis),len(basis)))
    for j in range(4):
        for i,row in enumerate(basis):
            if row[j]:
                prev=list(row)
                prev[j]-=1
                ops[j,index[tuple(prev)],i]=math.sqrt(row[j])
    return np.asarray(basis),index,ops


def observation(frame,u,B,charges):
    basis,index,ann=frame
    mass=np.asarray(CFG["masses"])
    q=np.asarray(charges)
    k=CFG["spring"]
    diag=CFG["trap_frequency"]**2+k/mass
    diag[0]+=CFG["trap_1_curvature_slope"]*u
    off=-k/math.sqrt(np.prod(mass))
    vals,U=np.linalg.eigh([[diag[0],off],[off,diag[1]]])
    freqs=np.sqrt(vals)
    energy=(basis[:,0]+basis[:,1]+1)*freqs[0]+(basis[:,2]+basis[:,3]+1)*freqs[1]
    normal_z=np.array([(ann[2*j].T+ann[2*j+1])/math.sqrt(freqs[j]) for j in range(2)])
    normal_p=np.array([1j*(ann[2*j].T-ann[2*j+1])*math.sqrt(freqs[j]) for j in range(2)])
    z=np.einsum("ij,jab->iab",U/np.sqrt(mass[:,None]),normal_z)
    p=np.einsum("ij,jab->iab",U*np.sqrt(mass[:,None]),normal_p)
    angular=(z.transpose(0,2,1)@p-z@p.conj().transpose(0,2,1))/(2j)
    magnetic=np.einsum("i,iab->ab",q/(2*mass),angular)
    diam=np.einsum("i,iab->ab",q*q/(8*mass),(z.transpose(0,2,1)@z+z@z.transpose(0,2,1))/2)
    sector=basis[:,0]-basis[:,1]+basis[:,2]-basis[:,3]
    positions=[index[(0,0,1,0)],index[(0,0,0,1)]]
    response=[]
    finite=[]
    for handed,i0 in zip((1,-1),positions):
        de=energy-energy[i0]
        def measure(operator):
            return [abs(component[:,i0])**2 for component in (operator,operator.T)]
        def channels(weights):
            quad=np.einsum("i,iab->ab",weights,z@z)
            hi,lo=measure(quad)
            return float((de**2)@(hi-lo))
        s=CFG["mechanical_drive_scale"]
        pure_e=channels(q)
        plus,minus=[channels(q+sign*s*mass) for sign in (1,-1)]
        mixed=(plus-minus)/(4*s)
        spin_result=mixed/32
        predicted=magnetic[i0,i0].real
        assert abs(spin_result-predicted)<2e-12
        # Closed finite zero-field basis for all quadrupole lines from this preparation.
        total=np.einsum("i,iab->ab",q,z)
        dipole=measure(total)
        lines={}
        for pos,x in enumerate(de):
            label=f"{x:.6f}"
            val=np.array([dipole[0][pos],dipole[1][pos]])
            if np.max(val)>1e-13:
                lines[label]=(np.asarray(lines.get(label,[0.,0.]))+val).tolist()
        indices=np.flatnonzero(sector==handed)
        # Omit the top shell: all products use the outer oscillator shell as padding.
        indices=indices[basis[indices].sum(axis=1)<basis.sum(axis=1).max()]
        hh=np.diag(energy[indices])-B*magnetic[np.ix_(indices,indices)]+B**2*diam[np.ix_(indices,indices)]
        values,vec=np.linalg.eigh(hh)
        entry=np.argmax(abs(vec[np.where(indices==i0)[0][0],:])**2)
        assert abs(vec[np.where(indices==i0)[0][0],entry])**2>.97
        finite.append(float(values[entry]))
        response.append({"helicity":handed,"electric_second_moment":pure_e,"plus":plus,"minus":minus,
                         "mixed":mixed,"magnetic_from_mixed":spin_result,"direct_orbital_moment":predicted,
                         "electric_dipole_lines":lines})
    return response,finite


def calculate():
    charges=CFG["charges"]
    u_step=CFG["actuator_step"]
    frames=[oscillators(n) for n in CFG["cutoffs"]]
    ref=frames[-1]
    obs,levels=observation(ref,0,CFG["field"],charges)
    def moment(u):
        return observation(ref,u,0,charges)[0][0]["magnetic_from_mixed"]
    derivative=(moment(u_step)-moment(-u_step))/(2*u_step)
    rows=[]
    def gap(frame,u,b):
        _,e=observation(frame,u,b,charges)
        return e[0]-e[1]
    for field in [CFG["field"],*CFG["weak_steps"]]:
        force_derivatives=[]
        for frame in frames:
            force_derivatives.append(-(gap(frame,u_step,field)-gap(frame,-u_step,field))/(2*u_step*field))
        rows.append({"B":field,"minus_signed_gap_over_2B":[-gap(fr,0,field)/(2*field) for fr in frames],
                     "signed_force_difference_per_B":force_derivatives})
    assert abs(rows[-1]["signed_force_difference_per_B"][-1]-2*derivative)<3e-7
    assert abs(rows[-1]["minus_signed_gap_over_2B"][-1]-obs[0]["magnetic_from_mixed"])<1e-6
    uniform=observation(ref,0,0,CFG["masses"])[0]
    assert uniform[0]["electric_dipole_lines"].keys()==uniform[1]["electric_dipole_lines"].keys()
    assert all(np.allclose(v,uniform[1]["electric_dipole_lines"][k])
               for k,v in uniform[0]["electric_dipole_lines"].items())
    return {"reference":obs,"finite_B_levels":levels,"mixed_moment_u_derivative":derivative,
            "finite_magnetic_force_tests":rows,"common_charge_to_mass_dipoles":uniform}


def close(a,b):
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,abs_tol=6e-8,rel_tol=1e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=calculate()
    path=HERE/"results.json"
    if check:
        assert close(result,json.loads(path.read_bytes()))
        print("3517 joint quadrupole moments and actual charged pair force passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
