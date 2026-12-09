import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evaluate(c):
    flip, gap, g = c["t"], c["delta"], c["g"]
    cap = c["capacity"]

    def partner(k, coupling):
        return np.array([[k*coupling, -flip], [-flip, gap]])

    reference = np.linalg.eigvalsh(partner(0,g))[0]
    b = [float(np.linalg.eigvalsh(partner(k,g))[0]-reference) for k in range(cap+1)]
    assert max(np.diff(b, n=2)) < 0

    def distribution(sites, particles):
        # Enumerate all histograms, including the multiplicity of each histogram.
        def visit(k, remaining, inventory, prefix):
            if k == cap:
                if inventory == k*remaining:
                    yield prefix + [remaining]
                return
            for count in range(remaining+1):
                yield from visit(k+1,remaining-count,inventory-k*count,prefix+[count])
        histograms = list(visit(0,sites,particles,[]))
        energy = lambda h: float(np.dot(h,b))
        best = min(histograms,key=energy)
        full,rem = divmod(particles,cap)
        assert abs(energy(best) - full*b[cap] - b[rem]) < 1e-12
        return {"sites": sites,"particles": particles,"minimum": energy(best),
                "ground_histogram_0_to_capacity": best,
                "occupation_pattern_multiplicity": math.factorial(sites)//math.prod(math.factorial(x) for x in best)}

    S, N = c["sites"], c["particles"]
    closed = distribution(S,N)
    open_sites = distribution(S+c["open_added_sites"],N)
    open_both = distribution(S+c["open_added_sites"],N+c["open_added_particles"])
    vol, dvol = c["initial_volume"], c["open_added_volume"]
    chem = open_both["minimum"] - closed["minimum"]
    assert abs(chem - b[cap]) < 1e-12
    assert 0 == open_sites["minimum"]-closed["minimum"]

    def molecule(v, deform_local):
        # Basis is left occupation 0,1,2 and a pair of tagged partner qubits.
        I = np.eye(2)
        charge = np.diag([1.,0.])
        blocks = np.zeros((12,12))
        matter = np.zeros_like(blocks)
        junction = np.zeros_like(blocks)
        site_g = g/v if deform_local else g
        j = c["bond_J"]*math.exp(-c["bond_exponential_slope"]*(v**(1/3)-1))
        for k in range(3):
            sl = slice(4*k,4*k+4)
            blocks[sl,sl] = np.kron(partner(k,site_g),I) + np.kron(I,partner(2-k,site_g))
            matter[sl,sl] = k*np.kron(charge,I) + (2-k)*np.kron(I,charge)
            if k < 2:
                following = slice(4*k+4,4*k+8)
                junction[following,sl] = math.sqrt((k+1)*(2-k))*np.eye(4)
                junction[sl,following] = junction[following,sl].T
        energies,states = np.linalg.eigh(blocks-j*junction)
        state = states[:,0]
        pop = np.sum(abs(state.reshape(3,4))**2,axis=1)
        jprime = -c["bond_exponential_slope"]*j/(3*v**(2/3))
        bond_force = float(jprime*(state@junction@state))
        site_force = float(g/v**2*(state@matter@state)) if deform_local else 0.
        return {"excess_energy": float(energies[0]-2*reference), "gap": float(energies[1]-energies[0]),
                "left_population":pop.tolist(),"p_local":site_force, "p_bond":bond_force,
                "p_material":site_force+bond_force}

    bond = []
    kspring = c["support_stiffness"]
    for deform in (False,True):
        at_one = molecule(1.,deform)
        dv = 1e-5
        fd = (molecule(1-dv,deform)["excess_energy"]-molecule(1+dv,deform)["excess_energy"])/(2*dv)
        assert abs(fd-at_one["p_material"])<1e-8
        def total_pressure(v):
            return molecule(v,deform)["p_material"]-kspring*(v-1)
        lo,hi=.7,1.3
        assert total_pressure(lo)>0>total_pressure(hi)
        for _ in range(48):
            mid=(lo+hi)/2
            if total_pressure(mid)>0:
                lo=mid
            else:
                hi=mid
        veq=(lo+hi)/2
        equil=molecule(veq,deform)
        assert abs(total_pressure(veq))<1e-12
        curvature=(total_pressure(veq-dv)-total_pressure(veq+dv))/(2*dv)
        assert curvature>0
        bond.append({"deform_local":int(deform),"unit_volume":at_one,"p_from_energy":fd,
                     "relaxed_volume":veq,"relaxed_matter_p":equil["p_material"],
                     "relaxed_support_p":-kspring*(veq-1),"total_bulk_curvature":curvature})
    assert abs(bond[0]["unit_volume"]["excess_energy"]-bond[1]["unit_volume"]["excess_energy"])<1e-14

    return {"b":b,"closed":closed,"frozen_one_per_site_energy":S*b[1],
            "open_sites":open_sites,"open_sites_and_cargo":open_both,"open_cargo_chemical_work":chem,
            "open_negative_energy_slope":-chem/dvol,"closed_p":0.,
            "reference_e":closed["minimum"]/vol,"bulk_equilibrium_energy_density":b[cap]/cap,
            "open_slope_with_site_construction":-(chem+c["alternative_site_energy"]*c["open_added_sites"])/dvol,
            "bond":bond}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=5e-8,abs_tol=2e-10), (x,y)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3310 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
