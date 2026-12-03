"""Two sequential bosonic packets, the same realised chain, its mirror, or a redraw."""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent


def scattering(words, energy, d, lambdas, lead):
    def tau(lam):
        return energy*(energy**2-d*d-2*lam**2)/(d*lam**2)
    k = np.arccos(tau(lead)/2)
    z = np.exp(1j*k)
    v = np.array([[z, z.conjugate()], [1., 1.]])
    inv = np.linalg.inv(v)
    cells = [inv@np.array([[tau(lam),-1.],[1.,0.]])@v for lam in lambdas]
    # Solve the spatial transfer separately for each word in a common port gauge.
    total = np.broadcast_to(np.eye(2), (len(words),2,2)).copy()
    for bits in words.T:
        total = np.asarray(cells)[bits]@total
    den = total[:,1,1]
    reflection = -total[:,1,0]/den
    transmission = z**(-words.shape[1])/den
    out = np.column_stack((reflection, transmission))
    np.testing.assert_allclose(abs(out[:,0])**2 + abs(out[:,1])**2,1.,atol=8e-14,rtol=0)
    return out


def slope_bound(length, emax, d, lambdas, lead):
    # Spectral norms of the lead eigenbasis and its derivative are bounded analytically.
    lead_coeff = (d*d+2.*lead**2)/(d*lead**2)
    sin_min = np.sqrt(1-(emax*lead_coeff/2)**2)
    kprime = lead_coeff/(2*sin_min)
    delta_prime = d*np.max(abs(1/lambdas**2-1/lead**2))
    delta = emax*delta_prime
    bprime = np.sqrt(2)*kprime*(2/sin_min**2+1/sin_min)
    cell = 1+delta/sin_min
    cellprime = kprime + delta_prime/sin_min+delta*bprime
    mprime = length*cell**(length-1)*cellprime
    return np.hypot(2*mprime,mprime+length*kprime)


def report():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    n, d = cfg["length"],cfg["bridge_energy"]
    lam = np.array(cfg["station_couplings"])
    lead = np.mean(lam**-2)**(-.5)
    words = (np.arange(2**n)[:,None] >> np.arange(n))%2
    reverse = words @ (1 << np.arange(n-1,-1,-1))
    np.testing.assert_array_equal(words[reverse],words[:,::-1])
    energies = [0., *cfg["energy_window"]]
    rows = []
    boundary_solve = run_path(str(HERE.parent/"2086"/"independent_check.py"))["scattering"]
    for energy in energies:
        out = scattering(words,energy,d,lam,lead)
        for idx in (0,len(words)//3,len(words)-2):
            reference = boundary_solve(energy,lam[words[idx]],lead,d)
            np.testing.assert_allclose(out[idx],reference,rtol=0,atol=8e-14)
        reflected = abs(out[:,0])**2
        np.testing.assert_allclose(reflected,reflected[reverse],rtol=0,atol=8e-14)
        np.testing.assert_allclose(out[:,1],out[reverse,1],rtol=0,atol=8e-14)
        # Orthogonal two-component determinant gives 1 - |overlap|^2 at unit norm.
        mirror_antisym = .5*abs(out[:,0]*out[reverse,1]-out[:,1]*out[reverse,0])**2
        for angle in cfg["angles_in_pi"]:
            u = (1+np.array([np.cos(np.pi*angle),np.sin(np.pi*angle)]))/2
            kernel = np.column_stack((u,1-u))
            p = .5*np.prod(kernel[words[:,:-1],words[:,1:]],axis=1)
            np.testing.assert_allclose(p,p[reverse],atol=1e-15)
            density = (out.T*p)@out.conj()
            mixed = float(np.linalg.det(density).real)
            mean_reflect = float(p@reflected)
            var = p@(reflected-mean_reflect)**2
            mirror = p@mirror_antisym
            if energy == 0:
                assert abs(mixed)+mirror+mean_reflect < 1e-20
            rows.append({"energy":energy,"preparation_phase_over_pi":angle,
                         "single_reflected_fraction":mean_reflect,
                         "two_reflections_same_or_mirror":mean_reflect**2 + var,
                         "two_reflections_independent_redraw":mean_reflect**2,
                         "swap_odd_same":0., "swap_odd_mirror":mirror,"swap_odd_redraw":mixed})
    center = energies[-1]
    width = .00005
    lip = slope_bound(n,center+width,d,lam,lead)
    budget = 2*lip*width
    records = []
    for row in rows[-len(cfg["angles_in_pi"]):]:
        central = min(row["swap_odd_mirror"],row["swap_odd_redraw"])
        floor = max(0.,np.sqrt(central)-budget)**2
        assert floor>0
        records.append({"preparation_phase_over_pi":row["preparation_phase_over_pi"],
                        "mirror_or_redraw_min_odd":floor,
                        "symmetric_absolute_readout_error_for_gap":floor/2,
                        "ideal_independent_pairs_for_at_least_95_percent_one_odd":
                            int(np.ceil(np.log(.05)/np.log1p(-floor)))})
    def tidy(x):
        if isinstance(x, dict):
            return {k:tidy(v) for k,v in x.items()}
        if isinstance(x,list):
            return [tidy(v) for v in x]
        if isinstance(x,(int,np.integer)):
            return int(x)
        return 0. if abs(x)<1e-20 else float(f"{x:.10g}")
    return tidy({"exact_port_probabilities":rows,"wavepacket":{
        "center":center,"maximum_halfwidth":width,"state_lipschitz_bound":lip,
        "uniform_square_root_odd_probability_error_bound":budget,"certified_rows":records}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    path = HERE/"independent_results.json"
    data = (json.dumps(report(),indent=2)+"\n").encode()
    if ap.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("registered two-packet result differs")
    else:
        path.write_bytes(data)
    print("2087 stored or reversed chain",hashlib.sha256(data).hexdigest()[:12])
