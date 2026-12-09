import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def simulate(cfg, cutoff):
    ell=np.arange(-cutoff,cutoff+1)
    I, J, M, flux, R = (cfg[k] for k in ("charge_inertia","frame_inertia","total_sector","flux","radius"))
    delta=cfg["difference_step"]
    def ham(sector, f, shift, rad=R):
        Ic=I*(rad/R)**2
        op=np.diag((ell-f)**2/(2*Ic)+(sector-ell)**2/(2*J)).astype(complex)
        for order, strength in zip(cfg["orders"], cfg["well_depths"]):
            move=-strength*np.exp(-1j*order*shift)/2
            idx=np.arange(len(ell)-order)
            op[idx+order,idx]+=move
            op[idx,idx+order]+=move.conjugate()
        return op
    mapped_flux=flux+I*M/J
    origin=ham(0,mapped_flux,0)
    h=ham(M,flux,0)
    shift=M**2/(2*J)+(flux**2-mapped_flux**2)/(2*I)
    np.testing.assert_allclose(h,origin+shift*np.eye(len(ell)),atol=2e-12)
    e,u=np.linalg.eigh(h)
    # Independent calibration on the frame-rest sector, with a finite flux difference.
    def energy0(f):
        return np.linalg.eigvalsh(ham(0,f,0))[0]
    slope=(energy0(mapped_flux+delta)-energy0(mapped_flux-delta))/(2*delta)-M/J
    support_at_rest= M-flux+I*slope
    def observables(psi):
        p=abs(psi)**2
        current=(ell-flux)/I
        mean=p@current
        var=p@(current-mean)**2
        force_flux=I/R*(mean**2+var)
        force_B=force_flux+2*flux/R*mean
        return dict(angular_current=mean,current_variance=var,frame_L=p@(M-ell),
                    radial_force_fixed_flux=force_flux,radial_force_fixed_B=force_B,
                    force_term_missed_by_mean=I*var/R)
    ground=observables(u[:,0])
    np.testing.assert_allclose(ground["frame_L"],support_at_rest,atol=3e-7)
    old,prior=np.linalg.eigh(ham(M,flux,cfg["preparation_shift"]))
    psi0=prior[:,0]
    energy=float(np.vdot(psi0,h@psi0).real)
    init=observables(psi0)
    series=[]
    for time in cfg["times"]:
        psi=u@(np.exp(-1j*e*time)*(u.conj().T@psi0))
        obs=observables(psi)
        np.testing.assert_allclose(obs["frame_L"]-init["frame_L"],
                                   -I*(obs["angular_current"]-init["angular_current"]),atol=1e-12)
        # Fixed preparation: take derivatives of the actual radius-dependent Hamiltonian.
        for kind in ("flux","B"):
            def work(rad):
                f=flux if kind=="flux" else flux*(rad/R)**2
                return np.vdot(psi,ham(M,f,0,rad)@psi).real
            force=-(work(R+delta)-work(R-delta))/(2*delta)
            np.testing.assert_allclose(force,obs["radial_force_fixed_"+kind],atol=1e-8)
        obs.update(time=time,frame_L_change=obs["frame_L"]-init["frame_L"],
                   frame_kinetic_change=(abs(psi)**2-abs(psi0)**2)@((M-ell)**2/(2*J)))
        series.append(obs)
    return dict(mapped_flux=mapped_flux,energy_offset=shift,lowest_energies=e[:4].tolist(),
                calibration_slope_M=slope,held_ground_frame_L=ground["frame_L"],ground=ground,
                ground_energy_from_sector_zero=energy0(mapped_flux)+shift,
                source_switch_work=energy-old[0],initial=init,times=series)
def compute(cfg):
    low,high=(simulate(cfg,c) for c in cfg["cutoffs"])
    np.testing.assert_allclose(low["lowest_energies"],high["lowest_energies"],atol=1e-11)
    for row,ref in zip(low["times"],high["times"]):
        np.testing.assert_allclose(list(row.values()),list(ref.values()),atol=1e-10)
    return high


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
