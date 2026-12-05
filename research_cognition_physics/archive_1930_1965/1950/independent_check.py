"""Energy-preserving, page-conditioned realisations of the 1938 heat contacts."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
N = np.diag([0.,1.])


def marginal(rho, subsystem):
    shaped = rho.reshape(2,2,2,2)
    axes = (1,3) if subsystem == "A" else (0,2)
    return np.trace(shaped, axis1=axes[0], axis2=axes[1])


def twirled_product(p_a,p_b,angle):
    """Three global phases remove coherence between total excitations 0,1,2."""
    total = np.zeros((4,4),complex)
    for k in range(3):
        phase = np.exp(2j*math.pi*k/3)
        a = [math.sqrt(1-p_a),math.sqrt(p_a)*phase]
        b = [math.sqrt(1-p_b),math.sqrt(p_b)*phase*np.exp(1j*angle)]
        state = np.kron(a,b)
        total += np.outer(state,state.conj())/3
    return total


def energy_preparation(angle,diagonal):
    """Use an initially empty, degenerate two-state register as the entropy sink."""
    # AB are 00,01,10,11. Flag 1 only marks a native 10.
    U = np.eye(8,dtype=complex)
    U[[2+1,4]] = U[[4,2+1]] # |01,1> <-> |10,0>
    rotation = np.eye(4,dtype=complex)
    a,b = diagonal[1:3]
    u,v = math.sqrt(a/(a+b))*np.exp(1j*angle),math.sqrt(b/(a+b))
    rotation[1:3,1:3] = [[u,-v],[v,u.conjugate()]]
    U = np.kron(rotation,I2) @ U
    energies = np.kron(np.diag([0.,1.,1.,2.]),I2)
    assert np.allclose(U.conj().T@U,np.eye(8)) and np.allclose(energies@U,U@energies)
    material = U@np.kron(np.diag(diagonal),np.diag([1.,0.]))@U.conj().T
    return np.trace(material.reshape(4,2,4,2),axis1=1,axis2=3)


def calculate():
    material = runpy.run_path(str(HERE.parent/"1935"/"check.py"))
    apparatus = runpy.run_path(str(HERE.parent/"1938"/"check.py"))
    U,_ = apparatus["routed_operation"](math.pi/3,math.pi/4,material)
    amplitude = material["old_transfer"]()
    s = abs(amplitude[0,0])**2
    assert np.allclose(amplitude,np.sqrt(s)*I2)
    p_a,p_b = 2/7,1/4
    diagonal = np.kron([1-p_a,p_a],[1-p_b,p_b])
    radius = math.sqrt(diagonal[1]*diagonal[2])
    phases = (math.pi/6,5*math.pi/6)
    states = [energy_preparation(angle,diagonal) for angle in phases]
    for rho,angle in zip(states,phases):
        assert np.allclose(rho,twirled_product(p_a,p_b,angle))
        assert np.allclose(np.diag(rho),diagonal)
        assert np.allclose(marginal(rho,"A"),np.diag([1-p_a,p_a]))
        assert np.allclose(marginal(rho,"B"),np.diag([1-p_b,p_b]))
    average = (states[0] + states[1])/2
    assert np.allclose(average[1,2],1j*radius/2)
    q = np.kron(np.eye(8),N)
    rf0 = np.diag([1.,0.])

    def net(pol,rho):
        original = np.kron(np.kron(pol,rf0),rho)
        return float(np.trace(q@(U@original@U.conj().T-original)).real)

    rows = {}
    central = (math.sin(math.pi/4)**2/2)*(p_a*math.sin(math.pi/3)**2-p_b)
    response = -math.sin(math.pi/3)*math.sin(math.pi/4)*math.cos(math.pi/4)
    for source,zpol in [("Zplus",np.diag([1.,0.])),("Zminus",np.diag([0.,1.]))]:
        values = [net(zpol,rho) for rho in states]
        assert np.allclose(net(zpol,average),np.mean(values))
        if source == "Zplus":
            assert np.allclose(values,[central+response*rho[1,2].real for rho in states])
        else:
            assert np.allclose(values,[-p_b/4]*2)
        rows[source] = {"net_B_gaps_per_delivered_with_page":values,
                        "joint_net_B_gaps_per_original_attempt_by_page":[s*x/2 for x in values],
                        "net_B_gaps_unread_per_original_attempt":s*float(np.mean(values)),
                        "joint_B_excited_per_original_attempt_by_page":[s*(x+p_b)/2 for x in values]}
    # The maps agree including any inert ancestor partner if the page is unread.
    for i in range(2):
        for j in range(2):
            unit = np.zeros((2,2),complex)
            unit[i,j] = 1
            def output(rho):
                return U@np.kron(np.kron(unit,rf0),rho)@U.conj().T
            assert np.allclose(output(average),(output(states[0])+output(states[1]))/2)
    radius_re = math.sqrt(radius**2-average[1,2].imag**2)
    amplitude_net = abs(response)*radius_re
    assert np.isclose(amplitude_net, max(rows["Zplus"]["net_B_gaps_per_delivered_with_page"])-central)
    # Dephasing at the local energy ports enforces the same conditional output in both cases.
    assert np.isclose(net(np.diag([1,0]),np.diag(diagonal)),central)
    return {"basis":["00","01","10","11"],"diagonal":diagonal.tolist(),
            "relative_phases_rad":list(phases), "RF_lower_gap":1,
            "coherence_AB_01_10_unread_imag":average[1,2].imag,
            "page_max_abs_real_coherence_offset":radius_re, "transfer_success_per_original":s,
            "results_at_original_gate":rows,"conditional_B_no_initial_measurement_center":central,
            "conditional_net_B_sharp_max_abs_contrast_half":amplitude_net,
            "max_symmetric_page_error_for_both_signs":(1-abs(central)/amplitude_net)/2,
            "dephased_before_gate_Zplus_conditional_per_delivery":central}


def stable(value):
    if isinstance(value,dict):
        return {k:stable(v) for k,v in value.items()}
    if isinstance(value,list):
        return [stable(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(f"{value:.11g}")
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=stable(calculate())
    path=HERE/"independent_results.json"
    payload=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ")
    else:
        path.write_text(payload,encoding="utf-8")
    print(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12])
