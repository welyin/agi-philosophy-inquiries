"""Two local dipolar clock transitions in one finite-contact elastic support."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
CONFIG = json.loads((BASE / "inputs.json").read_text(encoding="utf8"))
PARENT = json.loads((BASE / CONFIG["parent_inputs"]).read_text(encoding="utf8"))
PARENT_OUT = json.loads((BASE / CONFIG["parent_results"]).read_text(encoding="utf8"))
D = PARENT["high_pair_spacing"]
C3 = PARENT_OUT["pair_C3"]["internal"]
MU = CONFIG["mu"]
LAM = CONFIG["lambda"]
NU = LAM / (2 * (MU + LAM))
A = CONFIG["uniform_contact_ball_radius"]
FACTOR = 1 / (16 * math.pi * MU * (1 - NU))
EYE = np.eye(3)
AXIS = np.array(CONFIG["clock_axis"])
POL = np.array(CONFIG["electric_polarizations"])


def kelvin(vector):
    """Uniformly ball-averaged source AND receiver, including the self block."""
    r = np.linalg.norm(vector)
    if r == 0:
        return FACTOR * (3 - 4 * NU + 1 / 3) * 6 / (5 * A) * EYE
    assert r > 2 * A
    nn = np.outer(vector, vector) / r**2
    return FACTOR * (((3 - 4 * NU) * EYE + nn) / r
                     + A**2 / (5 * r**3) * (2 * EYE - 6 * nn))


def compliance(centers):
    blocks = np.empty((6, 6))
    for a,b in itertools.product(range(2), repeat=2):
        block = np.zeros((3, 3))
        for i,j in itertools.product([-1,1], repeat=2):
            separation = centers[a] - centers[b] + (i-j)*D*AXIS/2
            block += i*j*kelvin(separation)
        blocks[3*a:3*a+3, 3*b:3*b+3] = block
    assert np.max(abs(blocks-blocks.T)) < 1e-15
    assert min(np.linalg.eigvalsh(blocks)) > 0
    return blocks


def exchange(bond, polarization):
    r = np.linalg.norm(bond)
    t = polarization @ bond
    value = C3 * (r**-3 - 3*t**2*r**-5)
    gradient = C3 * (-3*bond/r**5 - 6*t*polarization/r**5 + 15*t*t*bond/r**7)
    return value,gradient


def relaxed(blocks, signs):
    """Stationary elastic energy with the full dipolar bond energy in each cell."""
    q = np.zeros((2,3))
    for _ in range(64):
        eg = [exchange(D*AXIS+x, p) for x,p in zip(q,POL)]
        force = np.array([-s*g for s,(_,g) in zip(signs,eg)])
        new = (blocks @ force.ravel()).reshape(2,3)
        if np.max(abs(new-q)) < 2e-16:
            break
        q = new
    else:
        raise AssertionError("No local stationary state")
    assert max(np.linalg.norm(q,axis=1)) < D*CONFIG["local_stop_displacement_over_d"]
    cost = 0.5*q.ravel() @ np.linalg.solve(blocks,q.ravel())
    return sum(s*e for s,(e,_) in zip(signs,eg)) + cost, np.max(np.linalg.norm(q,axis=1))/D


def arrangement(r, angle, force):
    theta = math.radians(angle)
    sep = r*np.array([math.cos(theta),0,math.sin(theta)])
    centers = np.array([np.zeros(3), sep])
    for i,j in itertools.product([-1,1], repeat=2):
        vector = sep+(i-j)*D*AXIS/2
        unit = vector/np.linalg.norm(vector)
        assert abs(POL[0]@POL[1]-3*(POL[0]@unit)*(POL[1]@unit)) < 1e-15
    block = compliance(centers)
    # On the declared passive-stop domain, the host dominates either branch.
    lower = D*(1-CONFIG["local_stop_displacement_over_d"])
    contraction = np.linalg.norm(block,2)*168*C3/lower**5
    invariant_radius = np.linalg.norm(block,2)*math.sqrt(2)*24*C3/lower**4
    assert contraction<1 and invariant_radius<D*CONFIG["local_stop_displacement_over_d"]
    linear = -force**2*block[0,3]
    u = math.cos(theta)
    poly = (3-4*NU)*(3*u*u-1)+2-15*u*u+15*u**4
    point = (force*D)**2*FACTOR*poly/r**3
    values = {s:relaxed(block,s) for s in itertools.product([-1,1],repeat=2)}
    nonlinear = sum(a*b*energy for (a,b),(energy,_) in values.items())
    assert abs(nonlinear/linear-1)<.003
    assert abs(linear/point-1)<.04
    gaps = [values[i,1][0] - values[i,-1][0] for i in [-1,1]]
    reverse = [values[1,i][0] - values[-1,i][0] for i in [-1,1]]
    assert abs((gaps[1]-gaps[0])-(reverse[1]-reverse[0])) < 1e-14
    return {"distance":r,"angle_deg":angle,"point_shift":point,"finite_contact_shift":linear,
            "local_contraction_bound":contraction,
            "relaxed_four_energy_shift":nonlinear, "clock_gaps_by_source":gaps,
            "source_gaps_by_clock":reverse, "max_relaxed_bond_change_over_d":max(v[1] for v in values.values()),
            "ramsey_one_radian_time":1/abs(linear),
            "conditional_radial_force_point":3*point/r}


def quantum_line(force):
    """Phonon ground-state overlap for an actual switch of the two end loads."""
    rho = CONFIG["mass_density"]
    cl,ct = math.sqrt((LAM+2*MU)/rho), math.sqrt(MU/rho)
    # x=ka; angular projection of |1-exp(ik_x d)|^2 onto each sound branch.
    nodes,weights = np.polynomial.legendre.leggauss(16)
    x = (np.arange(400)[:,None]+(1+nodes)/2).ravel()
    weights = np.tile(weights/2,400)
    s = x*D/A
    mean_cos = np.sinc(s/math.pi)
    u2_cos = mean_cos+2*np.cos(s)/s**2-2*np.sin(s)/s**3
    small = s<.1
    u2_cos[small] = 1/3-s[small]**2/10+s[small]**4/168-s[small]**6/6480
    al = 2*(1/3-u2_cos)
    at = 2*(1-mean_cos)-al
    sphere = 3*(np.sin(x)-x*np.cos(x))/x**3
    prefactor = force**2/(4*math.pi**2*rho)
    exponent = prefactor*np.sum(weights*sphere**2/x*(al/cl**3+at/ct**3))
    energy = prefactor*np.sum(weights*sphere**2/A*(al/cl**2+at/ct**2))
    # For x>=400, |B(x)| <= 3(1+1/400)/x^2, al+at<=4.
    tail = prefactor*9*(1+1/400)**2/(ct**3*400**4)
    return {"zero_temperature_elastic_line_fraction":math.exp(-exponent),
            "overlap_exponent":exponent,"exponent_upper_tail_bound":tail,
            "spectral_integral_sudden_phonon_energy":energy}


def compute():
    gap = 2*C3/D**3
    assert math.isclose(gap, 2*PARENT["detuning"])
    force = 3*gap/D
    rows = [arrangement(r, angle, force) for r,angle in
            itertools.product(CONFIG["center_distances"], CONFIG["angles_deg_in_xz_plane"])]
    self_comp = 2*(kelvin(np.zeros(3))[0,0]-kelvin(D*AXIS)[0,0])
    quantum = quantum_line(force)
    assert abs(quantum["spectral_integral_sudden_phonon_energy"]-force**2*self_comp/2)<1e-8
    half = len(rows)//2
    return {"dipolar_coefficient":C3,"isolated_clock_gap":gap,"end_force_change":force,
            "elastic_dipole_change":force*D, "bulk_modulus":LAM+2*MU/3,"poisson_ratio":NU,
            "sound_speeds_L_T":[math.sqrt((LAM+2*MU)/CONFIG["mass_density"]),math.sqrt(MU/CONFIG["mass_density"])],
            "self_compliance_axial":self_comp, "sudden_single_flip_relaxation_energy_linear":force**2*self_comp/2,
            "linear_continuum_quantum_clock":quantum, "rows":rows,
            "finite_double_distance_ratios":[rows[i+half]["finite_contact_shift"]/rows[i]["finite_contact_shift"] for i in range(half)]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=5e-14),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    path=BASE/"results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3374 reciprocal elastic shifts and cell relaxation verified")
    else:
        path.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf8")
