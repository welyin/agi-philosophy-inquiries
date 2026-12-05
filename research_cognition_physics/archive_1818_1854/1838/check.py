"""Emit the actual residual source from the 1836 boundary contact into opposite KG modes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-11,rtol=0)


def tensor_for_mode(momentum, mass_matrix, eigenmode, stress):
    """V times a one-quantum vacuum-subtracted T_ab; real and imaginary quadratures."""
    mass_sq = eigenmode @ mass_matrix @ eigenmode
    omega = math.sqrt(momentum@momentum+mass_sq)
    covector = np.r_[-omega,momentum]
    phi = eigenmode/math.sqrt(omega)
    dphi = np.outer(phi,covector)
    real = stress(phi,np.zeros_like(dphi),mass_matrix)
    imag = stress(np.zeros_like(phi),dphi,mass_matrix)
    return np.array(real)+np.array(imag)


def converter():
    # Ring ground, excited 1, excited 2, and KG vacuum, x pair, y pair.
    eye = np.eye(3)
    ground,a,b = eye
    initial = np.kron(eye,ground[:,None])
    g = np.zeros((9,9),complex)
    for source,target in [((a+b)/np.sqrt(2),a),((a-b)/np.sqrt(2),b)]:
        before,after = np.kron(source,ground),np.kron(ground,target)
        hop = np.outer(after,before)
        g += hop+hop.conj().T
    energies = np.array([0.,1.,1.])
    energy = np.diag((energies[:,None]+energies[None,:]).flatten())
    close(g@energy,energy@g)
    vals,vectors = np.linalg.eigh(g)
    u = (vectors*np.exp(-.5j*np.pi*vals))@vectors.conj().T
    close((u@initial).reshape(3,3,3)[1:],0.)
    return (u@initial)[:3,:]


def run():
    prior = runpy.run_path(str(HERE/CFG["source"]))
    gamma,live,old,contact,duration,s4,s6 = prior["prep"]()
    sigma = np.diag([.25,.25,.1,.1,.1,.1,.1])
    kg = runpy.run_path(str(HERE/CFG["matter"]))
    matrix = np.asarray(kg["MASS"],dtype=float)
    mass,rotation = np.linalg.eigh(matrix)
    close(mass,[1,4])
    eye = np.eye(3)
    tx,ty = [sum(tensor_for_mode(sign*axis,matrix,rotation[:,0],kg["stress"])
                 for sign in (1,-1)) for axis in eye[:2]]
    gap = 2*math.sqrt(1+mass[0])
    close(tx[0,0],gap)
    close(ty[0,0],gap)
    close(tx[0,1:],0)
    close(ty[0,1:],0)
    modes = converter()
    route = np.kron(modes,np.eye(7))
    close(route.conj().T@route,np.eye(21))
    directions = [np.r_[1,v/np.linalg.norm(v)] for v in np.asarray(CFG["directions"],float)]
    alpha = tx[1,1]/gap
    rows = {}
    for t in CFG["boundary_clock_multiples"]:
        evolution = old["unitary"](contact,t*duration)
        theta = t*math.pi/(2*math.sqrt(2))
        for lam in CFG["coherences"]:
            start = np.kron(gamma+lam*(live-gamma),sigma)
            after = route@evolution@start@evolution.conj().T@route.conj().T
            joint = after.reshape(3,7,3,7)
            # Full output conditioned only on the *actual* four/six sector gate.
            blocks = [np.trace(joint[:,s,:,s],axis1=1,axis2=3) for s in (slice(0,2),slice(2,7))]
            counts = np.real(np.array([np.diag(block) for block in blocks]))
            close(counts.sum(),1)
            for block in blocks:
                close(block[0,1:],0)
            delta = lam*math.sin(math.sqrt(2)*theta)**2/18
            close(counts[1].sum(),.5+delta)
            close(counts[:,1:].sum()+counts[1].sum(),4/9+.5)
            contrasts = counts[:,1]-counts[:,2]
            close(contrasts,[lam*(1+math.cos(math.sqrt(2)*theta)**2+2*math.cos(theta)**2)/18,2*lam/9])
            tensor = (counts[:,1].sum()*tx+counts[:,2].sum()*ty)/gap
            q = [k@tensor@k for k in directions]
            close(q[2]-q[3],(q[0]-q[1])/3)
            close(q[2]-q[3],alpha*sum(contrasts)/3)
            # Independent homogeneous length-strain probe: energy derivative at
            # fixed mode occupations; the observer's proper clock sets frequency.
            v = directions[2][1:]
            def summed_pair_energy(eps):
                inverse = np.linalg.inv(np.eye(3)+2*eps*np.outer(v,v))
                frequencies = np.sqrt(mass[0]+np.diag(inverse)[:2])
                return 2*frequencies@counts[:,1:].sum(axis=0)/gap
            h = 1e-5
            measured = -(summed_pair_energy(h)-summed_pair_energy(-h))/(2*h)
            assert abs(measured-v@tensor[1:,1:]@v)<2e-10
            clean = lambda x: round(float(x),10)
            rows[f"t{t}_lambda{lam}"] = {
                "six_probability":clean(counts[1].sum()),
                "independent_shell_mean_change":clean((s6-s4)*delta),
                "residual_KG_energy_over_gap":clean(tensor[0,0]),
                "joint_axis_imbalances_four_six":list(map(clean,contrasts)),
                "null_contractions_times_volume_over_gap":list(map(clean,q)),
                "two_oblique_difference_over_gap":clean(q[2]-q[3])}
    last = rows["t2_lambda1"]["two_oblique_difference_over_gap"]
    assert last>4*CFG["directional_energy_resolution_in_gap_units"]
    return {"equal_mass_sector":1,"resonance_gap_KG_units":round(gap,10),
            "momentum_of_each_pair":[0,0,0],"rows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    saved = HERE/"results.json"
    if args.check:
        if result != json.loads(saved.read_bytes()):
            raise ValueError("Stored result differs")
        print("1838 PASS",hashlib.sha256(saved.read_bytes()).hexdigest()[:12])
    else:
        saved.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
