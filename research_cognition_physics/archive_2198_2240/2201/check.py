"""Energy-preserving dockings of the actual 2199 source, including two named cargo rails."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
CFG = json.loads((ROOT / "inputs.json").read_bytes())
SHAPE = (2, 2, 3, 2, 2, 2, 2)  # A, B, W, A0, A1, B0, B1
SIZE = math.prod(SHAPE)
LABEL = np.arange(SIZE).reshape(SHAPE)
COORD = np.array(np.unravel_index(np.arange(SIZE), SHAPE))
I2 = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
XX = np.kron(X, X)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(actual, target):
    np.testing.assert_allclose(actual, target, atol=2e-13, rtol=0)


def rounded(x):
    return float(f"{float(np.real(x)):.12g}")


def compute():
    previous = load("carrier", CFG["carrier_code"])
    rotate, source, weights, real_alpha = previous.load_source(
        json.loads((ROOT / CFG["carrier_settings"]).read_bytes()))
    old = load("preparation", CFG["preparation"])
    x = old.minimum_branch_transfer(*weights[1:3], abs(real_alpha))
    a0 = math.asin(math.sqrt(x / weights[1]))
    a1 = -math.asin(math.sqrt(x / weights[2]))
    lower = np.kron(np.eye(4), np.diag([-1., 1., 1.]))
    prep = lower @ rotate((a1-a0)/2) @ lower @ rotate((a1+a0)/2)
    hub_center = np.eye(12)[:, [1, 4, 7, 10]]
    close(prep @ hub_center @ np.diag(weights) @ hub_center.T @ prep.T, source)

    fa, fb = json.loads((ROOT / CFG["gaps"]).read_bytes())["approximate_larmor_Hz"]
    step = fa-fb
    total_hz = (fa*(COORD[0]+COORD[3]+COORD[4])
                + fb*(COORD[1]+COORD[5]+COORD[6]) + step*COORD[2])
    for pair in [(0, 3), (0, 4), (1, 5), (1, 6)]:
        close(total_hz[LABEL.swapaxes(*pair).ravel()], total_hz)
    for pulse in [prep, rotate(np.pi/2), rotate(-np.pi/2)]:
        full = np.kron(pulse, np.eye(16))
        close(full*(total_hz[:, None]-total_hz[None, :]), 0.)

    def source_op(pulse, columns):
        return np.kron(pulse, np.eye(16)) @ columns

    def exchange(rail, columns):
        p = LABEL.swapaxes(0, 3+rail).ravel()
        q = LABEL.swapaxes(1, 5+rail).ravel()
        angle = np.pi*CFG["rail_pulse_angles_over_pi"][rail]
        loaded = columns[p][q]
        return source_op(rotate(angle), loaded)[q][p]

    def code_columns(reverse=False):
        indices = []
        for h in range(4):
            for i, j in np.ndindex(2, 2):
                a, b = (j, i) if reverse else (i, j)
                indices.append(LABEL[h//2, h%2, 1, a, 1-a, b, 1-b])
        return np.eye(SIZE)[:, indices]

    loaded = source_op(prep, code_columns())
    target = source_op(prep, code_columns(reverse=True))
    start = source_op(prep.T, loaded)
    mid = exchange(0, start)
    qcols = np.array([i-j for i, j in np.ndindex(2, 2)])
    for k in range(16):
        close((COORD[2]-(1+qcols[k % 4]))*mid[:, k], 0.)
    close(source_op(prep, exchange(1, mid)), target)

    def pointer_read(vectors):
        # Read a fresh pointer only, or trace it out; retain all business outputs.
        ops = []
        for overlap in vectors:
            diag = np.asarray(overlap)[COORD[2]]
            cols = source_op(prep, exchange(1, diag[:, None]*mid))
            reduced = target.T @ cols
            small = reduced[:4, :4]
            close(cols, target @ np.kron(np.eye(4), small))
            ops.append(small)
        close(sum(op.T @ op for op in ops), np.eye(4))
        f = sum(abs(np.trace(op))**2 for op in ops)/16.
        plus = np.ones(4)/2
        clicks = [op @ plus for op in ops[1:]]
        prob = sum(v @ v for v in clicks)
        score = sum(v @ XX @ v for v in clicks)
        return [rounded(f), rounded(prob), rounded(score)]

    monitors = {
        "no_read": [[1, 1, 1]],
        "full_signed_work": [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        "absolute_angle": [[0, 1, 0], [1, 0, 1]],
        "signed_angle": [[0, 1, 0], [-1, 0, 1]],
    }
    modes = {name: pointer_read(vec) for name, vec in monitors.items()}
    close(modes["no_read"], [1., 0., 0.])
    close(modes["full_signed_work"], [3/8, .5, 0.])
    close(modes["absolute_angle"], [.5, .5, .5])
    close(modes["signed_angle"], [.25, .5, -.5])

    # One actual A clock entangled with an external R, B starts in the ground.
    # Its two inaccessible work states distinguish the terms exactly.
    raw = np.eye(SIZE)[:, [LABEL[0, 0, 1, 0, 0, 0, 0], LABEL[0, 0, 1, 1, 0, 0, 0]]]
    single = exchange(0, raw)
    close(single, np.eye(SIZE)[:, [LABEL[0, 0, 1, 0, 0, 0, 0], LABEL[0, 0, 2, 0, 0, 1, 0]]])
    work_states = np.eye(3)[:, [1, 2]]
    bare_f = (1 + work_states[:, 0] @ work_states[:, 1])/2

    # Four longitudinal visits on two arbitrary nondegenerate physical data.
    z = np.diag(np.repeat([1, 1, -1, -1], 3))
    axis = rotate(np.pi/4) @ z @ rotate(-np.pi/4)
    circuit = previous.control(axis, 1) @ previous.control(z, 0)
    joint = circuit @ circuit
    proj = np.diag(np.isin(np.arange(12), [4, 5, 6, 7]).astype(float))
    cz = np.diag([1., 1., 1., -1.])
    close(joint, np.kron(proj, cz)+np.kron(np.eye(12)-proj, np.eye(4)))
    d_energy = np.tile([0., fb, fa, fa+fb], 12)
    close(joint*(d_energy[:, None]-d_energy[None, :]), 0.)
    qualified = np.trace(proj @ source).real
    planck = json.loads((ROOT / CFG["spin_rows"]).read_bytes())["Planck_J_s"]
    return {
        "longitudinal_CZ_ready_active": rounded(qualified),
        "encoded_graph_test_all_ready_fidelity": rounded((1+3*qualified)/4),
        "sequential_swap_exact_old_columns": 16,
        "full_source_if_center_reversibly_reachable": 1.,
        "mid_work_prob_minus_zero_plus_uniform": [0.25, 0.5, 0.25],
        "mid_work_rms_J_per_ready_pair": rounded(step*planck/math.sqrt(2)),
        "warehouse_quantum_J": rounded(step*planck),
        "pointer_rows_Choi_fidelity_click_rate_click_times_XX": modes,
        "single_bare_clock_carbon_Bell_fidelity": rounded(bare_f),
        "zero_mean_work_after_both_rails_before_reprepare": True
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    encoded = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False)+"\n"
    if args.check:
        if result != json.loads((ROOT/"results.json").read_bytes()):
            raise SystemExit("stored results differ")
    else:
        (ROOT/"results.json").write_text(encoded, encoding="utf8")
    print("2201 resonant cargo audit PASS", hashlib.sha256(encoded.encode()).hexdigest()[:12])
