import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def observations(rho, h):
    return np.trace(rho@h).real


def partial_collisions(h, parity, flip, rate, temp):
    energy,u = np.linalg.eigh(h)
    labels = np.diag(u.conj().T@parity@u).real
    f = u.conj().T@flip@u
    pairs = []
    for low in range(4):
        for high in range(low+1,4):
            if labels[low]*labels[high] > 0:
                continue
            # Each fresh cell is thermal and has no parity charge.
            gap = energy[high]-energy[low]
            assert gap>1e-7 and abs(f[high,low])>1e-5
            excited = 1/(1+np.exp(gap/temp))
            cell = np.diag([0.,gap])
            duration = np.pi/(2*rate*abs(f[high,low]))
            free = np.kron(np.diag(energy),np.eye(2))+np.kron(np.eye(4),cell)
            exchange = np.zeros((8,8),complex)
            exchange[2*high,2*low+1] = rate*f[high,low]
            total = free+exchange+exchange.conj().T
            ev,basis = np.linalg.eigh(total)
            gate = ((basis*np.exp(-1j*duration*ev))@basis.conj().T).reshape(4,2,4,2)
            np.testing.assert_allclose((free@total-total@free),0.,atol=1e-12)
            pairs.append((gate,excited,gap,duration))
    assert len(pairs)==4
    return u,pairs


def experiment(model,material,cfg,cost):
    temp=cfg["temperature"]
    parity=np.kron(model["Z"],model["Z"])
    carrier=cost*(np.eye(4)-parity)/2
    flip=np.kron(model["X"],np.eye(2))
    radii=np.linspace(material["initial_radius"],material["final_radius"],cfg["radial_steps"]+1)
    def device(r):
        target,grad,_=model["model"](material,r,0,cfg["handedness"])
        return target+carrier,grad
    h0,_=device(radii[0])
    rho,ini=model["thermal"](h0,temp)
    heat=work=total_time=0.
    initial_carrier=observations(rho,carrier)
    initial_even=(1+observations(rho,parity))/2
    old=h0
    for r in radii[1:]:
        h,grad= device(r)
        work+=observations(rho,h-old)
        u,pairs=partial_collisions(h,parity,flip,cfg["contact_rate"],temp)
        rho=u.conj().T@rho@u
        for _ in range(cfg["passes"]):
            for gate,excited,gap,duration in pairs:
                initial=np.kron(rho,np.diag([1-excited,excited]))
                updated=gate.reshape(8,8)@initial@gate.reshape(8,8).conj().T
                four=updated.reshape(4,2,4,2)
                rho=np.trace(four,axis1=1,axis2=3)
                out_cell=np.trace(four,axis1=0,axis2=2)
                heat+=gap*(excited-out_cell[1,1].real)
                total_time+=duration
        rho=u@rho@u.conj().T
        old=h
    carrier_gain=observations(rho,carrier)-initial_carrier
    total_gain=observations(rho,h)-ini["energy"]
    np.testing.assert_allclose(total_gain,heat+work,atol=2e-11)
    ref,end=model["thermal"](h,temp)
    trace_distance=np.abs(np.linalg.eigvalsh(rho-ref)).sum()/2
    return dict(carrier_level_cost=cost,heat_from_cells=heat,compression_work=work,
                bare_carrier_gain=carrier_gain,material_energy_gain=total_gain-carrier_gain,
                initial_even=initial_even,final_even=(1+observations(rho,parity))/2,
                material_force=-observations(rho,grad),end_thermal_distance=trace_distance,
                reference_reversible_heat=temp*(end["entropy"]-ini["entropy"]),
                contact_time=total_time,spent_cells=cfg["passes"]*4*cfg["radial_steps"])


def compute(cfg):
    import runpy
    model=runpy.run_path(str(HERE/cfg["material_definition"]))
    material=json.loads((HERE/cfg["material_calibration"]).read_bytes())
    z=model["Z"];x=model["X"];eye=np.eye(2)
    parity=np.kron(z,z);total_parity=np.kron(parity,z)
    enc=np.zeros((8,4))
    for i,p in enumerate(np.diag(parity)):
        enc[2*i+int(p<0),i]=1.
    actual=np.kron(np.kron(x,eye),x)
    np.testing.assert_allclose(total_parity@enc,enc)
    np.testing.assert_allclose(actual@enc,enc@np.kron(x,eye))
    assert np.allclose(total_parity@actual,actual@total_parity)
    baseline=model["restricted_thermal_contact"](material,cfg["handedness"],cfg["temperature"])
    return {"without_local_parity_transport":baseline["heat_into_pair"],
            "loaded_contacts":[experiment(model,material,cfg,cost) for cost in cfg["carrier_costs"]]}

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
