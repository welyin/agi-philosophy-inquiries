"""Finite half-exchange words, invariant rail and reusable padding for unknown inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=4e-12, rtol=0)


def norm(matrix):
    return float(np.linalg.norm(matrix, 2))


def compact(value):
    return round(float(value), 12)


def half_swap(size, first, second):
    difference = np.eye(size)[:, first]-np.eye(size)[:, second]
    return np.eye(size)+(1j-1)*np.outer(difference, difference)/2


def local_group(repetitions):
    first, second = half_swap(3, 0, 1), half_swap(3, 1, 2)
    word = first @ second.conj().T
    conjugate = first @ word @ first.conj().T
    commutator = word @ conjugate-conjugate @ word
    close(commutator[0, 1], 0.75-0.5j)
    close(np.trace(word)-1, 0.5)
    probes = []
    for step in repetitions:
        circuit = np.linalg.matrix_power(word, step)
        angle = np.arccos(0.25)
        close(np.trace(circuit).real, 1+2*np.cos(step*angle))
        probes.append([step, *map(compact, abs(circuit[:, 0])**2)])
    return {"triangle_trace_on_dark": 0.5, "incompatible_axes_component": [0.75, -0.5],
            "return_and_other_address_probabilities": probes}


def rails(data_size, total):
    standard = np.eye(total)[:, :data_size]
    uniform = np.ones(total)/np.sqrt(total)
    local_uniform = np.ones(data_size)/np.sqrt(data_size)
    dark = np.eye(total)-np.outer(uniform, uniform)
    correction = 1/np.sqrt(1-data_size/total)-1
    embedded = dark @ standard @ (np.eye(data_size)+correction*np.outer(local_uniform, local_uniform))
    close(embedded.conj().T @ embedded, np.eye(data_size))
    close(uniform @ embedded, np.zeros(data_size))
    embedding_error = np.sqrt(2*(data_size/total)/(1+np.sqrt(1-data_size/total)))
    close(norm(standard-embedded), embedding_error)

    # A dense unitary on the data, and determinant compensation on a spare
    # dark line. This calculation constructs a target in the proved closure.
    sites = np.arange(data_size)
    fourier = np.exp(2j*np.pi*np.outer(sites, sites)/data_size)/np.sqrt(data_size)
    operation = np.eye(total)+embedded @ (fourier-np.eye(data_size)) @ embedded.conj().T
    spare = np.zeros(total)
    spare[-2:] = [1/np.sqrt(2), -1/np.sqrt(2)]
    close(embedded.conj().T @ spare, np.zeros(data_size))
    operation += (np.conj(np.linalg.det(fourier))-1)*np.outer(spare, spare)
    close(np.linalg.det(operation), 1)
    close(operation.conj().T @ operation, np.eye(total))
    close(operation @ uniform, uniform)
    error = norm(operation @ standard - standard @ fourier)
    assert error <= 2*embedding_error+2e-12

    # Address phase test. Its best operator error when an external path fixes
    # the common phase is achieved in closure by phasing a single dark vector.
    address = standard[:, 0]
    relative = dark @ address/np.sqrt(1-1/total)
    phase = np.eye(total)+(1j-1)*np.outer(relative, relative)
    ideal = np.eye(data_size, dtype=complex)
    ideal[0, 0] = 1j
    close(norm(phase @ standard - standard @ ideal), np.sqrt(2/total))
    close(np.linalg.det(phase), 1j)
    close(phase @ uniform, uniform)
    phase_free_lower = np.sqrt(2*(data_size-np.hypot(data_size-1, 1))/total)
    return {"d": data_size, "N": total, "all_unitaries_norm_upper_before_compilation": compact(2*embedding_error),
            "fourier_example_norm_error": compact(error),
            "single_address_phase_referenced_optimal_closure_error": compact(np.sqrt(2/total)),
            "single_address_phase_global_phase_allowed_lower": compact(phase_free_lower)}


def compute():
    inputs = json.loads((HERE/"inputs.json").read_bytes())
    source = json.loads((HERE/inputs["root_resource"]).read_bytes())
    assert source["linear_rail_steering"]["linear_rail_success"] == "5/64"
    assert source["linear_rail_steering"]["complete_source_filter_and_restored_frame_for_d5"] == "3/1024"
    return {**local_group(inputs["word_example"]["repetitions"]),
            "padded_material": [rails(*entry) for entry in inputs["uniform_bounds_examples"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), indent=2) + "\n").encode("utf8")
    output = HERE / "results.json"
    if args.check:
        if output.read_bytes() != data:
            raise SystemExit("Half-exchange results changed")
    else:
        output.write_bytes(data)
    print("2036", hashlib.sha256(data).hexdigest()[:12])
