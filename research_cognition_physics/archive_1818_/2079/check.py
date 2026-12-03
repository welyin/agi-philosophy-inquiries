"""Finite spectral distance challenges on the old nine-state material."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def graph_pair(edges, t, g, delta, target, twist=False):
    nodes = max(max(edge) for edge in edges)+1
    adj = np.zeros((nodes,nodes))
    for a,b in edges:
        value = t if twist and {a,b}=={2,3} else -t
        adj[a,b] = adj[b,a] = value
    unit = np.diag([1,1,1j])
    vector = unit.flatten()/np.sqrt(3)
    singlet = np.outer(vector,vector.conj())
    h_base = np.kron(adj,np.eye(9))-g*np.kron(np.eye(nodes),singlet)
    changed = h_base.copy()
    target_block = slice(9*target,9*(target+1))
    changed[target_block,target_block] -= delta*singlet
    return h_base,changed


def local_spectral_measure(h):
    energies,v = np.linalg.eigh(h)
    weights = (abs(v[:9])**2).sum(axis=0)/9
    assert np.isclose(weights.sum(),1.)
    return energies,weights


def local_chebyshev(energies, weights, center, radius, m):
    x = (energies-center)/radius
    assert np.max(np.abs(x)) < 1+1e-12
    coeff = np.zeros(m+1)
    coeff[m] = 1
    return np.dot(weights,np.polynomial.chebyshev.chebval(x,coeff))


def centered_differences(h, hp, center, radius, orders):
    original = local_spectral_measure(h)
    perturbed = local_spectral_measure(hp)
    return np.array([local_chebyshev(*perturbed,center,radius,m)-
                     local_chebyshev(*original,center,radius,m) for m in orders])


def compute():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    edges, target = cfg['common_bonds'], cfg['target']
    g,delta,center = cfg['onsite_gap'],cfg['extra_target_gap'],cfg['same_clock_energy_center']
    orders = cfg['dimensionless_moment_orders']
    eta = cfg['spectrometer_energy_error']
    port_tests=[]
    for t in cfg['two_port_hoppings']:
        radius = 2*t+(g+delta)/2
        h,hp = graph_pair(edges,t,g,delta,target)
        differences = centered_differences(h,hp,center,radius,orders)
        signal = -16*delta*(2*t**2)**2/(9*radius**5)
        assert np.allclose(differences,[0,0,signal],atol=1e-12)
        bounded_error = 2*orders[-1]**2*eta/radius
        half_signal = abs(signal)/2-bounded_error
        # Signed mean difference from two independent N-shot preparations.
        samples = math.ceil(4*math.log(2/cfg['confidence_failure'])/half_signal**2)
        port_tests.append(dict(t=t,K=radius,signals=np.round(differences,10).tolist(),
                               resolution_error_bound=round(bounded_error,10),
                               trials_per_setting_one_order=samples))
    all_edges = edges + cfg['graph_with_bypass_extra_edges']
    h,hp = graph_pair(all_edges,1.,g,delta,target,twist=True)
    radius=3.+(g+delta)/2
    orders_bypass = [1,3,5,7]
    bypass = centered_differences(h,hp,center,radius,orders_bypass)
    assert np.allclose(bypass,[0,0,0,-64*delta/(9*radius**7)],atol=1e-12)
    h,hp=graph_pair(edges,1.,g,delta,target,twist=True)
    h2,hp2=graph_pair(edges,1.,g,delta,target,twist=False)
    signed=local_spectral_measure(h); changed=local_spectral_measure(hp)
    for z in (1+1j,0.4j,-4j):
        local=lambda spec: np.sum(spec[1]/(z-spec[0]))
        assert abs(local(signed)-local(changed)) < 1e-12
    for pair in edges:
        a,b = pair
        indices = list(range(9*a,9*(a+1))) + list(range(9*b,9*(b+1)))
        for left,right in [(h,h2),(hp,hp2)]:
            assert np.allclose(np.linalg.eigvalsh(left[np.ix_(indices,indices)]),
                               np.linalg.eigvalsh(right[np.ix_(indices,indices)]))
    return {'raw_odd_orders':orders,'positive_scalar_hopping_ports':port_tests,
            'pi_flux_and_length_three_bypass':dict(orders=orders_bypass,
                       chebyshev_changes=np.round(bypass,11).tolist(),graph_distance=2,
                       first_detectable_perturbation_order=7),
            'balanced_pi_flux_without_bypass':'target dark for all elapsed times at the source'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    result = json.dumps(compute(),indent=2)
    path=HERE/'results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==json.loads(result)
    else:
        path.write_text(result+'\n',encoding='utf8')
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
