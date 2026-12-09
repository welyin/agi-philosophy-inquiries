"""Three directional coherent exchanges and the load of a finite angular reference."""
from pathlib import Path
import json
import math
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
S = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
EYE = np.eye(2)


def gates(c, order=1):
    a,b=S[0], c*S[0]+math.sqrt(1-c*c)*S[2]
    return [1j*a,1j*b,a@b if order==1 else b@a]


def bloch(cfg,k,c,order,rho=1):
    a,b,det=(cfg[key] for key in ("within_cell","across_cell","detuning"))
    parts=[]
    for axis,u in enumerate(gates(c,order)):
        term=b*np.exp(-1j*k[axis])*u
        if axis==2 and rho!=1:
            parts.extend([a*EYE+rho*term,math.sqrt(1-rho*rho)*term])
        else:
            parts.append(a*EYE+term)
    links=np.concatenate(parts)
    matrix=np.block([[0*EYE,links.conj().T],[links,det*np.eye(len(links))]])
    return np.linalg.eigh(matrix)


def analytic(cfg,k,c,rho=1):
    a,b,det=(cfg[key] for key in ("within_cell","across_cell","detuning"))
    x,y,z=np.sin(k)
    length=math.sqrt((x+c*y)**2+(1-c*c)*(y*y+rho*rho*z*z))
    center=3*(a*a+b*b)+2*a*b*rho*c*math.cos(k[2])
    mu=center+2*a*b*np.array([-length,length])
    split=np.sqrt(det*det+4*mu)
    return np.array([(det-split)/2,(det+split)/2]),np.array([(1-det/split)/2,(1+det/split)/2])


def measure(cfg,c,rho=1):
    k=np.array(cfg["heldout_momentum"])
    en,loads=analytic(cfg,k,c,rho)
    spin={}
    for order in (1,-1):
        full,vec=bloch(cfg,k,c,order,rho)
        np.testing.assert_allclose(full[[1,0,-2,-1]].reshape(2,2),en,atol=1e-14)
        park=vec[:2,0]
        spin[str(order)]=[float(np.vdot(park,o@park).real/np.vdot(park,park).real) for o in S]
        for row,column,idx in [(0,0,1),(0,1,0),(1,0,-2),(1,1,-1)]:
            assert abs(sum(abs(vec[2:,idx])**2)-loads[row,column]) < 1e-12
    a,b,det=(cfg[key] for key in ("within_cell","across_cell","detuning"))
    split0=math.sqrt(det**2+4*(3*(a*a+b*b)+2*a*b*rho*c))
    v=2*a*b/split0
    gram=np.array([[1,c,0],[c,1,0],[0,0,rho*rho*(1-c*c)]])
    return {"c":c,"overlap_z":rho,"bright_lines_at_node_gap":split0,
            "incoming_two_cone_high_port_load_at_node":[(1-det/split0)/2,(1+det/split0)/2],
            "squared_speed_tensor":(v*v*gram).tolist(),
            "principal_speeds":(v*np.sqrt(np.linalg.eigvalsh(gram))).tolist(),
            "low_high_energies_at_k":en.tolist(),"high_port_loads_at_k":loads.tolist(),
            "park_spin_xyz_of_lowest_at_k":spin}


def flight(cfg,radius,steps):
    # Fixed exact sectors L_i-n_i=0, on an open box. psi keeps port, spin, site and rotor shift.
    a,b,det=(cfg[key] for key in ("within_cell","across_cell","detuning"))
    u=gates(cfg["control_overlap"])
    inertia=cfg["rotor_inertia"]
    t=cfg["flight_time"]
    side=2*radius+1
    xyz=np.indices((side,)*3)-radius
    energy=np.sum(xyz*xyz,axis=0)/(2*inertia)
    psi=np.zeros((4,side,side,side,2),complex)
    psi[0,radius,radius,radius]=np.array([1,1j])/math.sqrt(2)
    def act(state):
        out=state*energy[None,:,:,:,None]
        out[1:]+=det*state[1:]
        out[1:]+=a*state[0]
        out[0]+=a*sum(state[1:])
        for j in range(3):
            i1=[slice(None)]*3
            i2=i1.copy()
            i1[j]=slice(1,None)
            i2[j]=slice(None,-1)
            dest=(j+1,*i1)
            src=(0,*i2)
            out[dest]+=b*(state[src]@u[j].T)
            out[src]+=b*(state[dest]@u[j].conj())
        return out
    for _ in range(steps):
        term=psi
        nxt=psi.copy()
        for m in range(1,19):
            term=(-1j*t/(steps*m))*act(term)
            nxt+=term
        psi=nxt
    prob=(abs(psi)**2).sum(axis=-1)
    pop_high=np.sum(prob[1:],axis=(1,2,3))
    pos=np.array([np.sum(x*prob) for x in xyz])
    total=np.vdot(psi,act(psi)).real
    kinetic=np.sum(prob*energy)
    assert abs(prob.sum()-1)<1e-12 and abs(total)<1e-11
    return {"mean_rotor_shift":pos.tolist(),"mean_real_package_position":(pos-pop_high/2).tolist(),
            "high_ports_xyz":pop_high.tolist(),"rotor_kinetic_gain":kinetic,
            "detuning_energy_gain":det*sum(pop_high),"hopping_energy_change":total-kinetic-det*sum(pop_high),
            "edge_probability":np.sum(prob[:,np.max(abs(xyz),axis=0)==radius]),
            "conserved_total_energy":total}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        for a,b in zip(x,y,strict=True):
            compare(a,b)
    else:
        np.testing.assert_allclose(x,y,atol=2e-11,rtol=2e-9)


def run(cfg):
    records=[measure(cfg,0),measure(cfg,cfg["control_overlap"]),
             measure(cfg,cfg["control_overlap"],cfg["relative_record_overlap"])]
    r=cfg["relative_box_radius"]
    sample=flight(cfg,r,32)
    convergence=flight(cfg,r+1,48)
    assert max(abs(np.array(sample["mean_rotor_shift"])-convergence["mean_rotor_shift"])) < 2e-8
    return {"cone_tests":records,"closed_flight":sample,"larger_box_closed_flight":convergence}


if __name__=="__main__":
    data=run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    target=BASE/"results.json"
    if "--check" in sys.argv:
        compare(data,json.loads(target.read_text(encoding="utf8")))
        print("3371 joint three-axis bands, port loads and bounded-flight recoil verified")
    else:
        target.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
