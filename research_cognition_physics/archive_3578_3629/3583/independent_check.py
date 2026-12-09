"""Force on each phase row, by diagonalizing the six finite star contacts."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRAVAIS = np.array([[1.,0.],[.5,np.sqrt(3.)/2]])
STEPS = np.array([[1,0],[0,1],[-1,1],[-1,0],[0,-1],[1,-1]])


def energy_force(rows, phases, basis):
    jumps = STEPS @ phases
    bonds = np.stack([offset@basis + np.roll(rows,-dj,axis=0)-rows
                      for offset,dj in zip(STEPS,jumps)],axis=1)
    length = np.linalg.norm(bonds,axis=2)
    g = np.sqrt(np.e)*length*np.exp(-length**2/2)
    hop = np.sqrt(np.e)*np.exp(-4*length**2)
    stars = np.zeros((len(rows),7,7))
    stars[:,1:,1:] = np.eye(6)
    stars[:,0,1:] = stars[:,1:,0] = g
    energies,states = np.linalg.eigh(stars)
    ground = states[:,:,0]
    radial = -8*length*hop + 2*ground[:,:1]*ground[:,1:]*g*(1/length-length)
    tensions = bonds*(radial/length)[:,:,None]
    forces = sum(tensions[:,i] - np.roll(tensions[:,i],dj,axis=0) for i,dj in enumerate(jumps))
    assert np.linalg.norm(forces.sum(axis=0))<1e-9
    return float(np.mean(energies[:,0]+hop.sum(axis=1))), forces


def dynamical(size, indices, basis, step):
    phase = np.cos(2*np.pi*np.arange(size)/size)[:,None]
    cols = []
    for pol in np.eye(2):
        contact = step*phase*pol
        _,plus = energy_force(contact,indices,basis)
        _,minus = energy_force(-contact,indices,basis)
        cols.append(-(phase*(plus-minus)).mean(axis=0)/step)
    dyn = np.array(cols).T
    assert np.max(np.abs(dyn-dyn.T))<4e-8
    return (dyn+dyn.T)/2


def modes(size, indices, basis, mass):
    matrix = dynamical(size,indices,basis,0.00008)
    second = dynamical(size,indices,basis,0.00004)
    d = (4*second-matrix)/3
    assert np.linalg.norm(d-second)<2e-8
    k = np.linalg.solve(basis, 2*np.pi*np.array(indices)/size)
    normal = k/np.linalg.norm(k)
    transverse = np.array([-normal[1],normal[0]])
    w2,v = np.linalg.eigh(d/mass)
    freq = np.sqrt(w2)
    # The fourfold convolution of equal-area boxes starts from rest.
    # Read velocity relative to the midpoint of that pulse.
    return k,normal,transverse,freq,v


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    prior = json.loads((HERE/cfg["equilibrium"]).read_bytes())
    spacing = prior["selected_spacing_in_s"]
    strain = 0.04
    mass = cfg["release_mass"]
    basis = spacing*BRAVAIS@np.diag(np.exp([strain,-strain]))
    area = abs(np.linalg.det(basis))
    prestress = []
    for pol in np.eye(2):
        step=0.00001
        def aff(h):
            return energy_force(np.zeros((1,2)),np.array([0,0]),basis@np.diag(np.exp(h*pol)))[0]
        prestress.append((aff(step)-aff(-step))/(2*step*area))
    axial = {}
    for size in (48,96,192):
        data = []
        for label,index in [("x",(2,1)),("y",(0,1))]:
            k,_,_,freq,_ = modes(size,index,basis,mass)
            invariant = np.prod(freq**2)/np.sum(freq**2)**2
            data.append({"direction":label,"phase_speeds":(freq/np.linalg.norm(k)).tolist(),
                         "invariant":invariant})
        axial[str(size)] = data
    size=96
    subpulse=8.
    count=4
    holdout=[]
    for index in [(4,3),(4,1)]:
        k,n,t,freq,v = modes(size,index,basis,mass)
        if not holdout:
            midpoint_to_read=2*np.pi/freq[1]
        shape = np.sinc(freq*subpulse/(2*np.pi))**count
        velocity = v @ ((v.T@n)*shape*np.cos(freq*midpoint_to_read))
        energy = np.sum(((v.T@n)*shape)**2)
        holdout.append({"index":list(index),"k":k.tolist(),
                  "angle_deg":np.degrees(np.arctan2(n[1],n[0])),
                  "omega":freq.tolist(),"fraction_of_L_kick_in_slow_eigenmode":(v[:,0]@n)**2,
                  "longitudinal_velocity_over_kick":velocity@n,
                  "signed_transverse_velocity_over_kick":velocity@t,
                  "work_over_instantaneous_kick_work":energy})
    assert abs(holdout[0]["signed_transverse_velocity_over_kick"]+
               holdout[1]["signed_transverse_velocity_over_kick"])<2e-8
    assert abs(holdout[0]["signed_transverse_velocity_over_kick"])>.10
    assert axial["192"][0]["invariant"]>axial["192"][1]["invariant"]
    ground = energy_force(np.zeros((1,2)),np.array([0,0]),basis)[0]
    lengths = np.linalg.norm(STEPS@basis,axis=1)
    gap = 1.-(ground-np.sum(np.sqrt(np.e)*np.exp(-4*lengths**2)))
    return {"stress_tensile_x_y_per_current_area":prestress,"axis_finite_boxes":axial,
            "pulse_duration":count*subpulse,"slow_source_spectral_amplitude_above_local_gap_bound":(2/(subpulse*gap))**count,
            "local_internal_gap":gap,"time_from_pulse_midpoint":midpoint_to_read,
            "mirror_receivers":holdout}


def check(actual,expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for k in actual:
            check(actual[k],expected[k])
    elif isinstance(actual,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            check(a,b)
    elif isinstance(actual,str):
        assert actual==expected
    else:
        np.testing.assert_allclose(actual,expected,rtol=4e-7,atol=2e-8)


if __name__=="__main__":
    out=HERE/"independent_results.json"
    res=calculate()
    if "--check" in sys.argv:
        check(res,json.loads(out.read_bytes()))
        print("3583 independent OK")
    else:
        out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
