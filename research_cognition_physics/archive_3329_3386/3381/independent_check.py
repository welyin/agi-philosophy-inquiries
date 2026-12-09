"""Ground energy in real magnetic unit cells of the loaded four-link insulator."""
import argparse
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE.parent/"3377"/"inputs.json").read_text(encoding="utf8"))
S = np.vstack([np.zeros(3), np.eye(3)])
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
I2 = np.eye(2, dtype=complex)


def material():
    f = np.eye(3)
    f[0, 1] = P["shear_Fxy"]
    d = (S-.25) @ f.T
    l = np.linalg.norm(d, axis=1)
    base = np.linalg.norm(S-.25, axis=1)
    k = P["kappa_reference"]
    weight = np.array(P["bare_reference_t_beta"])*np.sinh(k*base)
    angle = P["spin_angles_at_reference"] * (l/base)
    links = np.cos(angle)[:, None, None] * I2
    links[1:] += 1j * np.sin(angle[1:])[:, None, None] * PAULI
    links *= (weight / np.sinh(k*l))[:,None,None]
    change = np.sum(weight*(1/np.tanh(k*l)-1/np.tanh(k*base)))
    r = P["contact_amplitude_ratio_A_over_B"]
    onsite = np.array(P["onsites_reference"])+change*np.array([r,1/r])
    return links, d, onsite.mean(), (onsite[1]-onsite[0])/2


def phases(period, mode, amplitude, d):
    z = np.arange(period)[:,None]
    midpoint = z - (S[:,2]+.25)/2
    if mode == "uniform":
        # Gauge change on B_n makes all hoppings periodic for integer total flux.
        return amplitude*(d[:,1]*midpoint+z/4)
    if mode == "zero":
        return np.zeros((period,4))
    q = 2*np.pi/period
    component = 1 if mode == "transverse" else 2
    return amplitude*d[:,component]*np.sinc(q*d[:,2]/(2*np.pi))*np.cos(q*midpoint)


def energy(period, grid, twists, mode, amplitude, read_current=False):
    links, d, center, delta = material()
    bz = 2*np.pi*(np.arange(grid)+.5)/grid
    momenta = np.array(np.meshgrid(bz,bz,indexing="ij")).reshape(2,-1).T
    transverse = np.exp(-1j*momenta @ S[:,:2].T)
    peierls = np.exp(1j*phases(period,mode,amplitude,d))
    sums = []
    currents = np.zeros((period,4))
    for twist in 2*np.pi*(np.arange(twists)+.5)/twists:
        # Each kx,ky is a block; only the physical z seam gets a Bloch twist.
        for start in range(0,len(momenta),12):
            plane = transverse[start:start+12]
            b = np.zeros((len(plane),2*period,2*period),complex)
            for layer in range(period):
                dst = slice(2*layer,2*layer+2)
                for j, link in enumerate(links):
                    src_layer = layer-int(S[j,2])
                    seam = np.exp(-1j*twist) if src_layer<0 else 1.
                    u = 2*(src_layer%period)
                    ph = plane[:,j]*peierls[layer,j]*seam
                    b[:,dst,u:u+2] += ph[:,None,None]*link
            # The 2L lower levels are exactly C-sqrt(delta²+eig(B†B)).
            gram = b.conj().swapaxes(1,2) @ b
            if read_current:
                squared, right = np.linalg.eigh(gram)
                normalized = ((b @ right) / np.sqrt(delta*delta+squared)[:,None,:]) @ right.conj().swapaxes(1,2)
                for layer in range(period):
                    for j, link in enumerate(links):
                        prev = layer-int(S[j,2])
                        seam = np.exp(-1j*twist) if prev<0 else 1.
                        ph = plane[:,j]*peierls[layer,j]*seam
                        u = 2*(prev%period)
                        partner = normalized[:,2*layer:2*layer+2,u:u+2]
                        currents[layer,j] -= np.sum(partner.conj()*link*ph[:,None,None]).imag
            else:
                squared = np.linalg.eigvalsh(gram)
            sums.extend(2*center-np.sqrt(delta*delta+squared).sum(axis=1)/period)
    if read_current:
        currents /= twists*grid**2
        at_a = sum(np.roll(currents[:,j],-int(S[j,2])) for j in range(4))
        at_b = currents.sum(axis=1)
        kirchhoff = max(abs(at_a).max(), abs(at_b).max())
        assert kirchhoff < 2e-14
        weighted = (currents*phases(period,mode,1.,d)).sum()/period
        return dict(generalized_matter_force_per_cell=float(weighted),
                    max_site_current_imbalance=float(kirchhoff),
                    four_link_currents_at_layer3=currents[3].tolist())
    return float(np.mean(sums))


def compute():
    uniform = []
    for period, grid in [(12,12),(24,12),(48,12),(24,18)]:
        zero = energy(period,grid,2,"zero",0.)
        flux = 2*np.pi/period
        magnet = energy(period,grid,2,"uniform",flux)
        uniform.append(dict(period=period,xy_mesh=grid,z_boundary_twists=2,
                            flux_per_projected_elementary_area=flux,
                            ground_energy_zero_per_cell=zero,
                            ground_energy_change_per_cell=magnet-zero,
                            magnetic_curvature=2*(magnet-zero)/flux**2))
    base = {h["period"]:h for h in uniform if h["xy_mesh"]==12}
    lines = []
    for period in [12,24]:
        a = .12
        q = 2*np.pi/period
        zero = base[period]["ground_energy_zero_per_cell"]
        record = dict(period=period,q=q,xy_mesh=12)
        for amp in (a, a/2):
            transverse = energy(period,12,2,"transverse",amp)-zero
            record["full_amplitude" if amp==a else "half_amplitude"] = dict(
                A_y=amp,energy_change_per_cell=transverse,magnetic_curvature=4*transverse/(amp*q)**2)
        longitudinal = energy(period,12,2,"longitudinal",a)-zero
        assert abs(longitudinal)<5e-14
        record["longitudinal_control_energy_change"]=longitudinal
        lines.append(record)
    assert all(x["magnetic_curvature"]<0 for x in uniform)
    assert all(x["half_amplitude"]["magnetic_curvature"]<0 for x in lines)
    values = [h["magnetic_curvature"] for h in uniform[:3]]
    extrap = (4*values[2]-values[1])/3
    kernel = (4*lines[1]["half_amplitude"]["magnetic_curvature"]-
              lines[0]["half_amplitude"]["magnetic_curvature"])/3
    _, _, _, delta = material()
    current = energy(24,12,2,"transverse",.12,read_current=True)
    amp_step = .00025
    minus = energy(24,12,2,"transverse",.12-amp_step)
    plus = energy(24,12,2,"transverse",.12+amp_step)
    current["minus_energy_derivative"]=float((minus-plus)/(2*amp_step))
    assert abs(current["minus_energy_derivative"]-current["generalized_matter_force_per_cell"])<2e-10
    return dict(uniform_flux=uniform,periodic_zero_net_flux=lines,
                weak_uniform_extrapolation=extrap,long_wavelength_transverse_extrapolation=kernel,
                spectral_gap_lower_bound_all_flux=2*abs(delta),transverse_current=current)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            compare(u,v)
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=4e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=compute()
    file=HERE/"independent_results.json"
    if args.check:
        compare(json.loads(file.read_text(encoding="utf8")),output)
        print("3381 independent OK")
    else:
        file.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
