"""Finite-volume Peierls ground energies and forces without a response kernel."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import json
import math
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
ANGLE = 0.06346488749200994
GAIN = 0.6334456339281676
RATIOS = np.array([(math.sqrt(5) - 1) / 2, (math.sqrt(5) + 1) / 2])


def dispersion(k, angle):
    c, s = np.cos(angle), np.sin(angle)
    return (2 * (c*np.sin(k) - s*np.sin(3*k)),
            -2 * (s*np.sin(k) + c*np.sin(3*k)),
            2 * (c*np.cos(k) - 3*s*np.cos(3*k)))


def quarter(size):
    assert size % 4 == 0
    k = 2 * np.pi * np.arange(size // 4 + 1) / size
    weights = np.full(k.shape, 4 / size)
    weights[[0, -1]] *= 0.5
    return k, weights


def levels(angle):
    return (GAIN * (np.cos(angle)+np.sin(angle)) * RATIOS,
            GAIN * (np.cos(angle)-np.sin(angle)) * RATIOS)


def no_field(size, nz, angle):
    ks, ws = quarter(size)
    kz, wz = quarter(nz)
    fs, dfs, _ = dispersion(ks, angle)
    fz, dfz, _ = dispersion(kz, angle)
    fxy2 = fs[:, None]**2 + fs[None, :]**2
    fdxy = (fs*dfs)[:, None] + (fs*dfs)[None, :]
    wxy = ws[:, None] * ws[None, :]
    energy = torque = 0.
    for m, dm in zip(*levels(angle)):
        for z, dz, w in zip(fz, dfz, wz):
            e = np.sqrt(fxy2 + z*z + m*m)
            energy -= w * np.sum(wxy*e)
            torque += w * np.sum(wxy*(fdxy + z*dz + m*dm)/e)
    return np.array([energy, torque, 0.])


def magnetic(size, nz, angle, pattern, control, q=0.):
    x = np.arange(size)
    stagger = (-1.)**x
    if pattern == "uniform":
        winding = int(control)
        assert winding == control and math.gcd(abs(winding), size) == 1
        ay = 2*np.pi*winding*x / size
        dphase = np.zeros(size)
        kys = [0.]
    else:
        dphase = np.sqrt(2)*np.cos(q*x)/(2*np.sin(q/2))
        ay = control*dphase
        kys = 2*np.pi*np.arange(size)/size
    one = np.roll(np.eye(size), 1, axis=0)
    one += one.T.copy()
    three = np.roll(np.eye(size), 3, axis=0)
    three += three.T.copy()
    c, s = np.cos(angle), np.sin(angle)
    dx = c*one + s*three
    dtheta = -s*one + c*three
    kz, wz = quarter(nz)
    fz, dfz, _ = dispersion(kz, angle)
    energy = torque = field_force = 0.
    diag = np.diag_indices(size)
    for ky in kys:
        fy, dfy, vy = dispersion(ky+ay, angle)
        h = dx.copy()
        h[diag] += stagger*fy
        lam, vec = np.linalg.eigh(h)
        tangent = dtheta.copy()
        tangent[diag] += stagger*dfy
        dlam = np.sum(vec*(tangent @ vec), axis=0)
        blam = (stagger*vy*dphase) @ np.square(vec)
        for m, dm in zip(*levels(angle)):
            e = np.sqrt(lam[:, None]**2 + fz**2 + m*m)
            energy -= np.mean(e @ wz)
            torque += np.mean(((lam[:, None]*dlam[:, None] + fz*dfz + m*dm)/e) @ wz)
            field_force += np.mean((lam*blam) * ((1/e) @ wz))
    return np.array([energy, torque, field_force]) / len(kys)


def release(read):
    angle = ANGLE
    t0 = read(angle)[1]
    for _ in range(8):
        slope = (read(angle+.0003)[1] - read(angle-.0003)[1])/.0006
        delta = read(angle)[1]/slope
        angle -= delta
        if abs(delta) < 5.e-13:
            break
    obs = read(angle)
    assert slope < 0 and abs(obs[1]) < 1.e-11
    return angle, obs[0], t0


def site_trace(size, angle, ay):
    """Direct diagonalization of every directed path on the original sites."""
    n = size**3
    xyz = np.indices((size,)*3).reshape(3,-1).T
    hs = np.zeros((n,n), complex)
    for i in range(3):
        eta = (-1.)**xyz[:, :i].sum(axis=1)
        for length, amplitude in ((1, np.cos(angle)), (3, -np.sin(angle))):
            dest = xyz.copy()
            dest[:, i] = (dest[:, i] + length) % size
            ids = np.ravel_multi_index(dest.T, (size,)*3)
            phase = np.exp(1j*length*ay) if i == 1 else 1.
            hs[np.arange(n), ids] += -1j*amplitude*eta*phase
    hs += hs.conj().T.copy()
    parity = (-1.)**xyz.sum(axis=1)
    energy = 0.
    for m in levels(angle)[0]:
        for sign in (1., -1.):
            eig = np.linalg.eigvalsh(hs + np.diag(sign*m*parity))
            energy += np.minimum(0., eig).sum()/n
    return float(energy)


def run():
    size, nz = 4, 64
    x = np.indices((size,)*3)[0].ravel()
    small = {}
    for label, control in (("uniform",1),("wave",.13)):
        q = np.pi/2
        ay = (2*np.pi*x/size if label == "uniform"
              else np.sqrt(2)*control*np.cos(q*x)/(2*np.sin(q/2)))
        projected = magnetic(size,size,ANGLE,label,control,q)
        step = 2.e-5
        tau = -(site_trace(size,ANGLE+step,ay)-site_trace(size,ANGLE-step,ay))/(2*step)
        direct = site_trace(size,ANGLE,ay)
        assert abs(direct-projected[0]) < 4.e-14 and abs(tau-projected[1]) < 2.e-8
        small[label] = {"full_site_energy":direct, "full_site_torque_fd":tau,
                        "reduced_energy":projected[0], "reduced_torque":projected[1]}
    uniform = []
    for size in (48,96,192,384):
        b = 2*np.pi/size
        zero_angle,zero_energy,_ = release(lambda th:no_field(size,nz,th))
        read = lambda th:magnetic(size,nz,th,"uniform",1)
        minimum,free_energy,_ = release(read)
        fixed = read(zero_angle)
        delta = minimum-zero_angle
        assert delta > 0 and free_energy < fixed[0]
        opposite = magnetic(size,nz,zero_angle,"uniform",-1)
        assert np.max(np.abs(opposite-fixed)) < 1.e-12
        uniform.append({"Lx_Ly":size,"Lz":nz,"flux_angle":b,"zero_angle":zero_angle,
                        "applied_energy_at_zero_angle":fixed[0]-zero_energy,
                        "torque_at_zero_angle":fixed[1],"released_angle_change":delta,
                        "released_minus_clamped":free_energy-fixed[0],
                        "twice_work_over_b2":2*(fixed[0]-zero_energy)/b**2,
                        "torque_over_b2":fixed[1]/b**2,"shift_over_b2":delta/b**2,
                        "relax_energy_over_b4":(free_energy-fixed[0])/b**4})
    reversal = []
    size = 128
    zero_angle,zero_energy,_ = release(lambda th:no_field(size,nz,th))
    for winding in (11,19,23,31):
        read = lambda th:magnetic(size,nz,th,"uniform",winding)
        minimum,free_energy,_ = release(read)
        fixed = read(zero_angle)
        reversal.append({"winding":winding,"flux_angle":2*np.pi*winding/size,
                         "zero_angle":zero_angle,"applied_work":fixed[0]-zero_energy,
                         "torque":fixed[1],"released_angle":minimum,
                         "released_minus_clamped":free_energy-fixed[0]})
    assert reversal[0]["torque"] > 0 > reversal[2]["torque"]
    waves = []
    size = 32
    zero_angle, zero_energy, _ = release(lambda th:no_field(size,nz,th))
    for num in (1,4,8,10,15):
        q = 2*np.pi*num/size
        b = .02
        read = lambda th:magnetic(size,nz,th,"wave",b,q)
        minimum,free_energy,_ = release(read)
        fixed = read(zero_angle)
        de = 1.e-5
        derivative = (magnetic(size,nz,zero_angle,"wave",b+de,q)[0]
                      - magnetic(size,nz,zero_angle,"wave",b-de,q)[0])/(2*de)
        assert abs(derivative+fixed[2]) < 3.e-8
        torque_b = (magnetic(size,nz,zero_angle,"wave",b+de,q)[1]
                    - magnetic(size,nz,zero_angle,"wave",b-de,q)[1])/(2*de)
        source_theta = (read(zero_angle+de)[2]-read(zero_angle-de)[2])/(2*de)
        assert abs(torque_b-source_theta) < 5.e-8
        waves.append({"q_over_pi":q/np.pi,"rms_flux":b,"zero_angle":zero_angle,
                      "clamped_field_work_per_site":fixed[0]-zero_energy,
                      "torque_at_zero_angle":fixed[1],"released_angle_change":minimum-zero_angle,
                      "relax_energy":free_energy-fixed[0],"force_on_flux_control":fixed[2],
                      "dtorque_db":torque_b,"dsourceforce_dtheta":source_theta})
    return {"angle":ANGLE,"gain":GAIN,"tiny_full_hamiltonian":small,
            "uniform_magnetic_cells":uniform,"uniform_128_128_64_reversal":reversal,
            "zero_net_flux_waves_32_32_64":waves}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert np.isclose(a,b,rtol=3.e-7,atol=3.e-9), (a,b)


if __name__ == "__main__":
    data = run()
    path = BASE / "independent_results.json"
    if "--check" in sys.argv:
        compare(data,json.loads(path.read_text(encoding="utf8")))
        print("3419 actual Peierls cells, released support and source reciprocity verified.")
    else:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
