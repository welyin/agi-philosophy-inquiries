"""Physical free-stream loads, a static Einstein response, and a passive compliance bound."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
P = json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("previous_curvature",BASE.parent/"2659/check.py")
tensors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tensors)
ETA = np.diag([-1.,1.,1.,1.])


def einstein_response(k):
    wave = np.array([0.,0.,0.,k])
    metric_basis = [np.diag([1.,0.,0.,0.]),np.diag([0.,1.,1.,0.])]
    map_to_source = []
    for h in metric_basis:
        _,ric,_ = tensors.curvature_from_metric(wave,h)
        G = ric - .5 * ETA * np.sum(ETA*ric)
        assert np.max(abs(G.imag)) < 1.e-12
        assert np.max(abs(G-np.diag([G[0,0],G[1,1],G[1,1],0.]))) < 1.e-12
        map_to_source.append([G[0,0].real,G[1,1].real])
    inverse = np.linalg.solve(np.array(map_to_source).T,np.eye(2))*P["coupling_kappa"]
    readout = np.diag([1.,2.]) @ inverse
    return readout / (2*P["coupling_kappa"]/k**2)


def physical_sources(k):
    count = P["samples"]
    z = 2*np.pi*np.arange(count)/count
    cosine = np.cos(k*z)
    v = P["velocity"]
    gamma = 1/np.sqrt(1-v*v)
    # Occupations in the common lab frame. m=1 and all moving particles have energy gamma.
    columns = []
    for dr,dp in P["source_basis"]:
        t = P["amplitude"]*cosine
        moving = P["moving_energy_density"] + 2*dp*t/v**2
        still = P["stationary_energy_density"] + (dr-2*dp/v**2)*t
        assert min(still.min(),moving.min()) > 0
        rho = still+moving
        stress = np.zeros((count,3,3))
        momentum = np.zeros((count,3))
        for direction in ([v,0,0],[-v,0,0],[0,v,0],[0,-v,0]):
            vel = np.array(direction)
            stress += moving[:,None,None]*np.outer(vel,vel)/4
            momentum += moving[:,None]*vel/4
        assert np.max(abs(momentum))+np.max(abs(stress[:,:,2]))<1.e-12
        assert abs(rho.mean()-P["moving_energy_density"]-P["stationary_energy_density"])<1.e-12
        assert abs((still+moving/gamma).mean()-
                   P["stationary_energy_density"]-P["moving_energy_density"]/gamma)<1.e-12
        columns.append([2*np.mean(cosine*f)/P["amplitude"] for f in (rho,stress[:,0,0],stress[:,1,1])])
    return np.array(columns)


def passive_example(k):
    # A physical spring graph stiffness; Gram property allows arbitrary extra stable material coordinates.
    links = np.array([[1.,-1.,0.],[0.,1.,-1.]])
    K = np.diag([2.,1.,3.])+k*k*(links.T @ links)
    C = np.array([[2.,-1.],[1.,1.],[0.,2.]])
    response = C.T @ np.linalg.solve(K,C)
    assert np.linalg.eigvalsh(response).min()>0
    return response


def merit():
    targets = []
    for k in P["wavenumbers"]:
        target = einstein_response(k)
        assert np.allclose(target,[[.5,1.],[1.,0.]],atol=1.e-12,rtol=0)
        recovered = physical_sources(k)
        assert np.allclose(recovered,[[1.,0.,0.],[0.,1.,1.]],atol=1.e-12,rtol=0)
        targets.append(target)
    target=targets[0]
    best_entrywise = np.outer([3.,2.],[3.,2.])/10
    assert abs(np.max(abs(best_entrywise-target))-.4)<1.e-12
    assert abs(np.linalg.det(best_entrywise))<1.e-12
    # Conserved probe reads the first-order energy shift at fixed canonical momentum.
    step=1.e-5
    v=P["velocity"]
    gamma=1/np.sqrt(1-v*v)
    p0=gamma*v
    def energy(p,h0,hp):
        return np.sqrt(1-h0)*np.sqrt(1+p*p/(1+hp))
    numerical=[]
    for p in (0.,p0):
        E=np.sqrt(1+p*p)
        derivatives=[]
        for h0,hp in ((step,0.),(0.,step)):
            derivatives.append((energy(p,h0,hp)-energy(p,-h0,-hp))/(2*step))
        assert np.allclose(derivatives,[-E/2,-p*p/(2*E)],atol=1.e-9,rtol=0)
        numerical.append(np.round(derivatives,7).tolist())
    eta = v*v/2
    material_ports = np.array([[1.,1.],[0.,eta]])
    raw_target = material_ports.T @ target @ material_ports
    raw_limit = eta**2 / (2+4*eta)
    raw_passive = raw_target + raw_limit*np.array([[1.,-1.],[-1.,1.]])
    assert abs(np.linalg.det(raw_passive)) < 1.e-12
    assert np.linalg.eigvalsh(raw_passive).min() > -1.e-12
    resp=passive_example(P["wavenumbers"][0])
    return {"round":2663,"normalized_Einstein_work_matrix":target.tolist(),
            "eigenvalues":np.round(np.linalg.eigvalsh(target),10).tolist(),
            "minimum_entrywise_error_for_positive_compliance":.4,
            "nearest_example_rank_one":best_entrywise.tolist(),
            "raw_equal_energy_matter_work_matrix":np.round(raw_target,10).tolist(),
            "raw_equal_energy_minimum_entrywise_error":round(raw_limit,10),
            "normalized_source_columns":np.round(physical_sources(1),8).tolist(),
            "probe_energy_derivative_rest_moving":numerical,
            "positive_network_example":np.round(resp,9).tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=merit()
    # Remove platform-dependent signed zero from the output of Fourier sums and linear solves.
    for key in ("normalized_Einstein_work_matrix","normalized_source_columns"):
        x=np.array(data[key])
        data[key]=np.where(abs(x)<1.e-12,0.,x).tolist()
    blob=json.dumps(data,indent=2,sort_keys=True)+"\n"
    path=BASE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=data:
            raise SystemExit("2663 replay differs")
    else:
        path.write_text(blob,encoding="utf-8")
    print("2663 main",hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
