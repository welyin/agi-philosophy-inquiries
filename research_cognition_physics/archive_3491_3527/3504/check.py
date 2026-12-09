"""Three coexisting finite-relay seas and one isolated one-charge ring per face."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/"inputs.json").read_text("utf8"))
BASE = json.loads((ROOT/P["baseline"]).read_text("utf8"))
GAMMA = BASE["strain"]["log_slope"]
KAPPA = BASE["inverted_parallel_exchanges"]
C2 = BASE["active_hopping"]**2 + 2*BASE["relay_arm"]**2/(1+KAPPA)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAG = load_module("ring_sea_magnetic", P["magnetic_module"])
OPT = load_module("ring_sea_electric", P["optical_module"])


def geometry(u):
    sides = np.exp([u, -u, 0.])
    hopping = np.exp(-GAMMA*(sides-1))
    return sides, hopping


def soft_magnetic(m, gap, hopping, order, frequency_order):
    """Index-axis answer; rotate the physical (z,x,y) to (q,A,other)."""
    j = hopping[[2,0,1]]
    w = 2*j*j/gap
    k = (np.arange(order//2)+.5)*2*np.pi/order
    grid = [k[:, None, None], k[None, :, None], k[None, None, :]]
    s, c = [np.sin(p) for p in grid], [np.cos(p) for p in grid]
    zeta = sum(v*(1-t) for v,t in zip(w, c))
    odd = [v*t for v,t in zip(j, s)]
    odd2 = sum(d*d for d in odd)
    total = 0.
    for freq, wt in MAG.positive_frequencies(frequency_order):
        a,b = MAG.relay(freq, gap)
        zz, mm = 1+b*zeta, m+a*zeta
        den = (freq*zz)**2 + odd2 + mm**2
        g = tuple(-field/den for field in (1j*freq*zz, *odd, mm))
        wz = w[0]*s[0]
        dden = 2*(freq**2*zz*b*wz + odd[0]*j[0]*c[0] + mm*a*wz)
        deriv = (1j*freq*b*wz, j[0]*c[0], 0, 0, a*wz)
        gp = tuple(-(entry + dden*coef)/den for entry,coef in zip(deriv, g))
        v0,vy,vm = -1j*freq*b*w[1]*s[1], j[1]*c[1], a*w[1]*s[1]
        magnet = np.sqrt(w[0]*w[1])*c[0]*c[1]
        u0,um = -1j*freq*b*magnet, a*magnet
        trace = (-2*MAG.vertex_trace(gp,gp,v0,vy,vm)
                 + 2*MAG.cross_trace(gp,g,v0,vy,vm,u0,um) + MAG.minus_double_w(g,g,u0,um))
        total += wt*float(np.mean(trace.real))
    return total


def sea(u, order, frequency_order):
    sides,j = geometry(u)
    rows = []
    for m in P["masses"]:
        gap = KAPPA*m
        ei = OPT.bulk(order,m,gap,j,2*j*j/gap,sides,[0])["x:1"]["electric"]
        mi = soft_magnetic(m,gap,j,order,frequency_order)*(sides[2]*sides[0])**2
        rows.append([ei,mi])
    return dict(per_mass_x_zx=rows, total_x_zx=np.sum(rows,axis=0).tolist())


def ring_static(sides, hopping, i, j):
    return (sides[i]*sides[j])**2*hopping[i]*hopping[j]/(4*(hopping[i]+hopping[j]))


def ring_ed(sides, hoppings, i, j):
    li, lj = sides[i],sides[j]
    ti, tj = hoppings[i],hoppings[j]
    x = np.array([-.5,.5,.5,-.5])*li
    def ham(phi, electric):
        h = np.diag(-electric*x).astype(complex)
        for n, hop in enumerate((ti,tj,ti,tj)):
            o = (n+1)%4
            h[o,n] = -hop*np.exp(1j*phi/4)
            h[n,o] = h[o,n].conjugate()
        return h
    e, v = np.linalg.eigh(ham(0.,0.))
    strengths = abs(v[:,1:].conj().T @ (x*v[:,0]))**2
    polar = 2*np.sum(strengths/(e[1:]-e[0]))
    q, omega = P["ring_probe_qz"],P["ring_probe_frequency"]
    phase = q*lj/2
    wavevertex = np.zeros((4,4),complex)
    for left,right,angle in ((0,1,-phase),(3,2,phase)):
        coupling = 1j*ti*li*np.exp(1j*angle)
        wavevertex[right,left] = -coupling
        wavevertex[left,right] = coupling
    lines = abs(v[:,1:].conj().T@wavevertex@v[:,0])**2
    gaps = e[1:] - e[0]
    two_axis_strength = (ti*li*np.sin(phase))**2
    assert abs(lines[-1]-two_axis_strength)<2e-13
    exact_kernel = ti*li**2-2*np.sum(lines*gaps/(gaps*gaps-omega**2))
    calc_kernel = ti*li**2 - 2*(ti*li)**2*(
                  np.cos(phase)**2*(2*ti)/((2*ti)**2-omega**2)
                  + np.sin(phase)**2*(2*(ti+tj))/((2*(ti+tj))**2-omega**2))
    assert abs(exact_kernel-calc_kernel)<2e-13
    flux, field = P["ring_flux_check"],P["ring_electric_amplitude_check"]
    exact_flux = -np.sqrt(ti**2+tj**2+2*ti*tj*np.cos(flux/2))
    exact_elect = -tj-np.sqrt(ti**2+(li*field/2)**2)
    assert abs(np.linalg.eigvalsh(ham(flux,0))[0]-exact_flux)<2e-14
    assert abs(np.linalg.eigvalsh(ham(0,field))[0]-exact_elect)<2e-14
    assert abs(polar-li**2/(4*ti))<2e-14
    return dict(energy_levels=e.tolist(), optical_gap=2*ti, oscillator_strength=float(sum(strengths)),
                single_ring_polarizability=polar, finite_flux_work=exact_flux-e[0],
                finite_static_electric_energy_change=exact_elect-e[0],
                finite_q_kernel_of_zx_ring=exact_kernel, two_axis_line_weight=two_axis_strength,
                two_axis_line_frequency=2*(ti+tj))


def assembled(u, tau, substrate, ring_gamma=GAMMA):
    sides,j = geometry(u)
    t = tau*np.exp(-ring_gamma*(sides-1))
    ex, mzx = substrate["total_x_zx"]
    er = sides[0]**2/(2*t[0])
    mr = ring_static(sides,t,2,0)
    return dict(sea_electric=ex, sea_magnetic=mzx, ring_electric=er, ring_magnetic=mr,
                electric=ex+er, magnetic=mzx+mr, magnetic_index=(mr+mzx)/(sides[2]*sides[0])**2,
                squared_speed=(mr+mzx)/(ex+er), target_squared_z=C2*(sides[2]*j[2])**2)


def run():
    scale = BASE["strain"]["u"]
    steps = P["derivative_steps"]
    deformations = sorted(set([0.,-scale,scale]+[sign*h for sign in (-1,1) for h in steps]))
    order, frequency = P["orders"][-1]
    high = {u:sea(u,order,frequency) for u in deformations}
    coarse = {u:sea(u,*P["orders"][0]) for u in [0.,scale,-scale]}
    archived = json.loads((ROOT/P["three_full_seas"]).read_text("utf8"))
    soft_ref = np.array(archived["coexisting_three_e_M_ratio"][:2])
    e,m = high[0.]["total_x_zx"]
    assert max(abs(np.array([e,m])-soft_ref))<2e-7
    diff = m-C2*e
    tau = -4*diff+np.sqrt((4*diff)**2+4*C2)
    devices = {}
    for name,t0 in (("original_one_step",P["ring_base_hopping_one_step"]),("matched_once",tau)):
        ports = {u:assembled(u,t0,v) for u,v in high.items()}
        basic = ports[0.]
        derivs = {}
        for key in ("electric","magnetic","magnetic_index","squared_speed"):
            est = [(ports[h][key]-ports[-h][key])/(2*h) for h in steps]
            derivs[key] = dict(coarse=est[0],fine=est[1],extrapolated=(4*est[1]-est[0])/3)
        force_phi = -derivs["magnetic_index"]["extrapolated"]/4
        force_b = -derivs["magnetic"]["extrapolated"]/4
        assert abs(force_b-force_phi+basic["magnetic"]/2)<1e-9
        lengths, t = geometry(scale)
        devices[name] = dict(t0=t0, unstrained=basic, z_propagation_at_positive_strain=
                             dict(x_polarized=ports[scale],y_polarized=ports[-scale]),
                             slopes_x_at_rest=derivs, holding_stripe_forces_per_amplitude_squared=
                             dict(index_flux=force_phi, physical_B_total=force_b,
                                  physical_B_minus_flux=force_b-force_phi),
                             exact_zx_ring_at_positive_strain=ring_ed(lengths,t0*t,0,2))
    assert abs(devices["matched_once"]["unstrained"]["squared_speed"]-C2)<2e-12
    # Only the rings' length law changes in this diagnostic. Everything is calibrated at u=0.
    h=steps[-1]
    sd = np.array([(np.array(high[step]["total_x_zx"])-np.array(high[-step]["total_x_zx"]))/(2*step)
                   for step in steps])
    eprime,mprime = (4*sd[1]-sd[0])/3
    mr,er = tau/8,1/(2*tau)
    alt_gamma = (mprime-C2*eprime+2*(mr-C2*er))/(mr/2+C2*er)
    alt = {str(s):assembled(s,tau,high[s],alt_gamma) for s in (-scale,scale)}
    alt_slope = (assembled(h,tau,high[h],alt_gamma)["squared_speed"]-
                 assembled(-h,tau,high[-h],alt_gamma)["squared_speed"])/(2*h)
    assert abs(alt_slope)<2e-4
    return dict(common_matter_squared=C2, bare_sea={str(s):high[s] for s in (-scale,0.,scale)},
                spatial_frequency_refinement={str(s):(np.array(high[s]["total_x_zx"])-
                        np.array(coarse[s]["total_x_zx"])).tolist() for s in coarse},
                zero_strain_reference_difference=(np.array([e,m])-soft_ref).tolist(),
                devices=devices, alternate_ring_length_slope=dict(gamma=alt_gamma,
                        finite_difference_residual=alt_slope, finite_strain=alt))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=8e-8,rel_tol=5e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = ROOT/"results.json"
    if args.check:
        assert close(result,json.loads(path.read_text("utf8"))), "3504 mismatch"
        print("3504 ring, two polarizations and shear-load check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
