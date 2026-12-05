"""Two local energy-conserving stations, a fixed-total reference and public flag."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def projector(vector):
    return np.outer(vector, vector.conj())


def extend_local(vector, addresses, size):
    out = np.zeros(size, complex)
    out[addresses] = vector
    return out


def simulate(reference, amplitudes, strict):
    """Build both real station effects, not a joint allowed-everything projector."""
    p = reference.diagonal().real
    levels = len(p)
    n_max = levels-1
    size = 2*levels
    joint = np.zeros((size*size, size*size), complex)
    coeff = 0.0
    for n in range(n_max):
        square = p[n]*p[n+1]
        if square == 0:
            continue
        visibility = abs(reference[n+1, n])/np.sqrt(square)
        if strict and not np.isclose(visibility, 1, atol=1e-12, rtol=0):
            continue
        local = [n_max-n, levels+n_max-n-1]
        remote = [levels+n, n+1]
        strength = 1/(amplitudes[0]**2/p[n] + amplitudes[1]**2/p[n+1])
        coeff += strength
        for sign in [-1, 1]:
            eraser = extend_local(np.array([1, sign])/np.sqrt(2), remote, size)
            phase = np.exp(1j*np.angle(reference[n+1, n]))
            adjusted = amplitudes*np.array([1, sign*phase])/np.sqrt(p[n:n+2])
            local_filter = extend_local(adjusted*np.sqrt(strength), local, size)
            joint += np.kron(projector(local_filter), projector(eraser))
    # Each station has a path/balance bit and its separate reference half.
    local_energy = np.concatenate([np.arange(levels), 1+np.arange(levels)])
    for energies in [np.repeat(local_energy, size), np.tile(local_energy, size)]:
        assert np.max(abs((energies[:, None]-energies[None, :])*joint))<1e-11
    assert np.linalg.eigvalsh(joint).max() < 1+1e-11
    # Restrict to the true material encoding of branch bit j and ancestor n.
    addresses = [size*(j*levels+n_max-n)+(1-j)*levels+n
                 for j in range(2) for n in range(levels)]
    packed = joint[np.ix_(addresses, addresses)].reshape(2, levels, 2, levels)
    effect = np.einsum("iajb,ba->ij", packed, reference)
    if strict:
        assert np.allclose(effect, coeff*projector(amplitudes), atol=1e-11)
    return coeff, effect


def branch_test(effect, amplitudes, ground):
    # Under the old writer and program, g0 gives I/3, while g2 gives a Q/b.
    identity = np.eye(3)
    direction = np.array([1., 2., 2.])/3
    pu = projector(direction)
    blocks = [identity/3, amplitudes[0]/amplitudes[1]*(pu-identity/3)]
    bell = np.eye(3).ravel()/np.sqrt(3)
    acted = [np.kron(k,identity)@bell for k in blocks]
    yes = sum(effect[j,i]*np.outer(acted[i],acted[j].conj())
              for i in range(2) for j in range(2))
    # The six old pointer Kraus operators yield D(X)=(trX I+X+X^T)/5.
    swap = np.eye(9).reshape(3,3,9).transpose(1,0,2).reshape(9,9)
    full = (np.eye(9)+3*projector(bell)+swap)/15
    no = full-yes
    assert np.linalg.eigvalsh(no).min() > -1e-12
    assert np.allclose(ground*yes+(1-ground)*yes+no, full)
    thermal = lambda x: float((ground*np.vdot(x, sum(
        effect[j,i]*blocks[j].T@blocks[i] for i in range(2) for j in range(2))@x)).real)
    return yes, [thermal(direction), thermal(np.array([2.,-1.,0.])/np.sqrt(5))]


def compute(inp):
    amp = np.sqrt(inp["original_scalar_path_probabilities_in_w"])
    phase = inp["relative_test_phase_radians"]
    ground = inp["thermal_ground_probability"]
    p0 = amp[0]/amp.sum()
    records = {}
    for name, p, block in [
        ("no_extra_supply", [1.], [[1]]),
        ("two_equal", [.5,.5], np.ones((2,2))),
        ("two_optimized", [p0,1-p0], np.ones((2,2))),
        ("two_dephased", [.5,.5], np.eye(2)),
        ("four_equal", [.25]*4, np.ones((4,4))),
        ("four_middle_pair_only", [.25]*4, np.eye(4)+np.diag([0,1,0],1)+np.diag([0,1,0],-1)),
    ]:
        vec = np.sqrt(p)*np.exp(1j*phase*np.arange(len(p)))
        tau = projector(vec)*block
        strength, eff = simulate(tau, amp, True)
        yes, heat = branch_test(eff, amp, ground)
        target = np.array([1.,2.,2.])/3
        wanted = strength*amp[0]**2/3*projector(np.kron(target,target))
        assert np.allclose(yes,wanted)
        records[name] = {
            "accepted_effect_strength": round(strength, 12),
            "yes_probability_old_maximally_entangled_input": round(yes.trace().real,12),
            "positive_heat_probability_parallel": round(heat[0],12),
            "positive_heat_probability_orthogonal": round(heat[1],12) if heat[1]>1e-12 else 0.0,
        }
    visibility = inp["small_phase_loss_visibility"]
    tau = np.array([[1,visibility],[visibility,1]])/2
    exact, _ = simulate(tau, amp, True)
    _, fixed = simulate(tau, amp, False)
    _, heat = branch_test(fixed, amp, ground)
    assert np.isclose(heat[1], ground*(2/243)*(1-visibility))
    records["unflagged_one_percent_phase_loss_equal_populations"] = {
        "exact_strength": exact,
        "frozen_reader_parallel_positive_heat": round(heat[0],12),
        "frozen_reader_orthogonal_spurious_heat": round(heat[1],12),
    }
    records["optimal_two_level_local_reference_p0"] = round(p0,12)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    out = compute(json.loads((HERE/"inputs.json").read_bytes()))
    frozen = (json.dumps(out, indent=2, ensure_ascii=False)+"\n").encode()
    path = HERE/"results.json"
    if opt.check:
        assert path.read_bytes()==frozen, "stored output differs"
    else:
        with path.open("xb") as handle:
            handle.write(frozen)
    print(hashlib.sha256(frozen).hexdigest()[:12])
