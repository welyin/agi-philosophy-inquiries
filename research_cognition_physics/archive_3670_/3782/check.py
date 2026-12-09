import argparse
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent


class ChargedSheet:
    def __init__(self, nx, ny, sign):
        self.nx, self.ny = nx, ny
        self.sites = nx * ny
        self.nlow = self.sites // 3
        self.r, self.s = np.triu_indices(self.sites, 1)
        self.i, self.j = np.triu_indices(self.nlow, 1)
        base, edge_x, edge_y = np.zeros((3, self.sites, self.sites), complex)
        neighbor = np.zeros((self.sites, self.sites), bool)
        for y in range(ny):
            for x in range(nx):
                a = y * nx + x
                b = y * nx + (x + 1) % nx
                c = ((y + 1) % ny) * nx + x
                (edge_x if x == nx - 1 else base)[b, a] = -1
                (edge_y if y == ny - 1 else base)[c, a] = -np.exp(2j * np.pi * sign * x / 3)
                neighbor[a, b] = neighbor[b, a] = True
                neighbor[a, c] = neighbor[c, a] = True
        self.h0 = base + base.conj().T
        self.edge_x, self.edge_y = edge_x, edge_y
        self.contact = neighbor[self.r, self.s].astype(float)

    def orbital_frame(self, x, y):
        edge = np.exp(1j * x) * self.edge_x + np.exp(1j * y) * self.edge_y
        energies, orbitals = np.linalg.eigh(self.h0 + edge + edge.conj().T)
        return energies, orbitals[:, :self.nlow]

    def projected(self, x, y, vectors=False):
        _, u = self.orbital_frame(x, y)
        r, s = self.r[:, None], self.s[:, None]
        wedge = u[r, self.i] * u[s, self.j] - u[r, self.j] * u[s, self.i]
        occupied_contacts = wedge[self.contact.astype(bool)]
        matrix = occupied_contacts.conj().T @ occupied_contacts
        if vectors:
            energies, frame = np.linalg.eigh(matrix)
            return energies, wedge @ frame[:, :3]
        return np.linalg.eigvalsh(matrix)

    def pair_hamiltonian(self, h):
        r, s, p, q = self.r[:, None], self.s[:, None], self.r, self.s
        return (h[r, p] * (s == q) + h[s, q] * (r == p)
                - h[r, q] * (s == p) - h[s, p] * (r == q))

    def charged_curvature(self, x, y, penalty):
        ex = np.exp(1j*x) * self.edge_x
        ey = np.exp(1j*y) * self.edge_y
        ho = self.h0 + ex + ey + (ex + ey).conj().T
        e, u = np.linalg.eigh(ho)
        a, b = u[:, :self.nlow], u[:, self.nlow:]
        h = penalty * (np.eye(self.sites) - a @ a.conj().T)
        levels, v = np.linalg.eigh(self.pair_hamiltonian(h) + np.diag(self.contact))
        va, vb = v[:, :3], v[:, 3:]
        vels = []
        for edge in (ex, ey):
            dh = 1j * (edge - edge.conj().T)
            # Divided differences for the derivative of the lower band projector.
            mixing = (b.conj().T @ dh @ a) / (e[:self.nlow] - e[self.nlow:, None])
            dp = b @ mixing @ a.conj().T
            current = self.pair_hamiltonian(-penalty * (dp + dp.conj().T))
            vels.append(va.conj().T @ current @ vb)
        return 2 * np.sum((vels[0]*vels[1].conj()).imag
                          / (levels[:3,None] - levels[3:])**2) / 3

    def full_energies(self, x, y, penalty):
        _, u = self.orbital_frame(x, y)
        h = penalty * (np.eye(self.sites) - u @ u.conj().T)
        return np.linalg.eigvalsh(self.pair_hamiltonian(h) + np.diag(self.contact))

    def geometry(self, mesh):
        points = 2 * np.pi * np.arange(mesh) / mesh
        frames = {}
        for i, x in enumerate(points):
            for j, y in enumerate(points):
                _, frames[i, j] = self.projected(x, y, vectors=True)
        links = {}
        min_overlap = 1.
        for (i, j), frame in frames.items():
            for axis, endpoint in enumerate((((i+1) % mesh, j), (i, (j+1) % mesh))):
                dot = frame.conj().T @ frames[endpoint]
                phase, _ = np.linalg.slogdet(dot)
                min_overlap = min(min_overlap, np.linalg.svd(dot, compute_uv=False)[-1])
                links[i, j, axis] = phase
        angles = []
        for i, j in frames:
            loop = (links[i,j,0] * links[(i+1)%mesh,j,1]
                    * links[i,(j+1)%mesh,0].conjugate() * links[i,j,1].conjugate())
            angles.append(float(np.angle(loop)))
        return dict(mesh=mesh, discrete_index=sum(angles)/(2*np.pi),
                    max_face_angle=max(map(abs, angles)), min_link_singular_value=min_overlap)

    def audit_gap(self, mesh, guard, penalty):
        points = 2*np.pi*np.arange(mesh)/mesh
        orbital_gap = 3 - math.sqrt(3)
        drift = 2 * (2/self.nx + 2/self.ny) * np.pi / (mesh * orbital_gap)
        lower = math.inf
        sampled = math.inf
        width = 0.
        for x in points:
            for y in points:
                energies = self.projected(x, y)
                a, b = energies[2:4]
                sampled = min(sampled, b-a)
                width = max(width, a-energies[0])
                upper_a = (math.sqrt(max(0, a+guard)) + drift)**2
                lower_b = max(0, math.sqrt(max(0, b-guard)) - drift)**2
                lower = min(lower, lower_b - upper_a)
        return dict(mesh=mesh, nearest_twist_singular_value_drift=drift,
                    minimum_sampled_projected_gap=sampled, max_sampled_triplet_width=width,
                    projected_uniform_lower=lower, finite_penalty_uniform_lower=lower-1/(penalty-1))

def calculate(d):
    assert d["size"] == [6,3] and d["n_electrons"] == 2 and d["flux_turns_absolute"] == "1/3"
    plus = ChargedSheet(*d["size"], 1)
    penalty = d["high_band_cost_V"]
    geom = {}
    calibration = {}
    for sign in d["flux_signs"]:
        sheet = ChargedSheet(*d["size"], sign)
        geom[str(sign)] = [sheet.geometry(n) for n in d["mesh_sizes"]]
        calibration[str(sign)] = (1 + math.sin(2*math.pi*sign/3))/2
    gap = plus.audit_gap(d["gap_mesh"], d["dimensionless_energy_roundoff_allowance"], penalty)
    assert gap["finite_penalty_uniform_lower"] > 0
    e = plus.full_energies(0., 0., penalty)
    em = ChargedSheet(*d["size"], -1).full_energies(0., 0., penalty)
    h_over_k = 6.62607015e-34 / 1.380649e-23
    v_kelvin = d["interaction_over_h_GHz"] * 1e9 * h_over_k
    populations = {}
    for t in d["temperature_K"]:
        weights = np.exp(-(e-e[0]) * v_kelvin / t)
        populations[str(t)] = sum(weights[:3])/sum(weights)
    # A fixed polynomial in the unflattened local hopping uses the same path
    # coefficients for all twists. Hoeffding bounds its spectral step error.
    degree = d["majority_polynomial_degree"]
    radius = d["single_particle_spectral_radius_about_midgap"]
    assert degree % 2 == 1 and radius >= 1.5 * (1 + math.sqrt(3))
    separation = (3 - math.sqrt(3)) / (2 * radius)
    one_body_error = penalty * math.exp(-degree * separation**2 / 2)
    polynomial_gap = gap["finite_penalty_uniform_lower"] - 4 * one_body_error
    assert polynomial_gap > 0.
    holdouts = {}
    for turns in d["fixed_y_twists_turns"]:
        estimates = {}
        for count in d["ramp_quadrature_points"]:
            samples = [plus.charged_curvature(2*np.pi*j/count, 2*np.pi*turns, penalty)
                       for j in range(count)]
            estimates[str(count)] = 2 * np.pi * float(np.mean(samples))
        holdouts[str(turns)] = estimates
    return dict(calibration_quadrature=calibration, geometric_readout=geom,
                fixed_seam_transverse_pump_e=holdouts, levels=len(e),
                projected_space=math.comb(plus.nlow,2), gap_controls=gap,
                fixed_polynomial_effective_one_body_error=one_body_error,
                finite_path_model_gap_lower=polynomial_gap,
                zero_twist_full_gap=e[3]-e[2], zero_twist_triplet_width=e[2]-e[0],
                zero_twist_opposite_spectrum_max_delta=max(abs(e-em)),
                zero_twist_triplet_Gibbs_weight=populations,
                fraction_of_a_turn_momentum_tag_shift=d["n_electrons"]/plus.nx,
                uniform_one_percent_excitation_sufficient_K=v_kelvin*gap["finite_penalty_uniform_lower"]/math.log((len(e)-3)*99/3),
                numerics_are_model_predictions=True)

def canonical(v):
    if isinstance(v,dict):return {k:canonical(w) for k,w in v.items()}
    if isinstance(v,list):return [canonical(w) for w in v]
    if isinstance(v,(float,np.floating)):
        return 0. if abs(v)<1e-10 else float(format(v,'.8g'))
    return v

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    result = canonical(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    target = HERE/"results.json"
    if opts.check:
        assert result == json.loads(target.read_text(encoding="utf8"))
        print("3782 signed sheet, finite temperature, twist fibers and gap bounds reproduced")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
