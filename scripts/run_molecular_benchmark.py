"""Run FastVarSI for the molecular models in supplementary Tables III–V.

Run from the repository root with python -u scripts/run_molecular_benchmark.py.
Use --molecule-filter H4 --geometry-filter linear_R0.5 for a small example.
Table III uses FCI covariances for 37 models. Tables IV and V use CISD and
restricted HF covariances for the 28 neutral singlet models. Each model shares
one Tequila/PySCF build and its reference states across JW and BK.
The BK terms preserve the JW insertion order. SI is timed on every run and its
ordered groups are checked against the FCI run for the same mapping.
For FCI and CISD, seed groups with zero optimization variance stay fixed
during ICS. Every group is retained when evaluating the final FCI cost.
HF uses the all-electron driver's one-shot safeguard.

The ten method columns are FCI-reported epsilon^2 M. Check status=ok for
complete results. The FCI residual refers to the projected Hamiltonian.
max_sector_coupling records the largest individual matrix element connecting
that sector to its complement.

For each method, _stage_s times the last grouping, refinement or ICS step.
_runtime_s also includes the seed stages needed to run that method alone.
Both exclude setup, covariance construction and final FCI scoring. cov_runtime_s
times the optimization dictionary. report_cov_runtime_s repeats the shared FCI
build time for the mapping. runtime_total_s measures the per-state pass after
shared state preparation. Times are wall-clock seconds.

Rows with one run_id belong to a common model build. A rerun skips complete
models and retries incomplete sets together, replacing rows by entry_id.
Use --skip-failed to keep recorded failures and partial ICS results.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

# Import the all-electron driver first for its thread configuration and repository path.
if __package__:
    from . import run_varsi_all_electron as runner
else:
    import run_varsi_all_electron as runner

import numpy as np
from openfermion import QubitOperator
from openfermion.transforms import bravyi_kitaev_code
from pyscf import ci, lib
from pyscf.fci import cistring, spin_op
from scipy import sparse
from scipy.sparse.linalg import eigsh
from tequila.hamiltonian import QubitHamiltonian
from threadpoolctl import threadpool_limits

import fast_VarSI as fast
import hamiltonians_varsi as hv


REFERENCES = ("FCI", "CISD", "HF")
# Supplementary Table III includes both core settings for the first set of molecules.
PAPER_BOTH_CORE_SETTINGS = {"BH", "BeH", "BeH2", "CH", "H2O", "HF", "LiH", "NH", "NH3", "OH"}
PAPER_FROZEN_ONLY = {"B2", "Be2", "C2", "Li2", "N2"}
PAPER_CHAIN_GEOMETRIES = {"linear_R0.5", "linear_R1", "linear_R1.5", "linear_R2"}
METHODS = runner.METHOD_COLUMNS
FIELDS = runner.FIELDNAMES[:-len(METHODS)] + [
    "run_id", "max_sweeps", "allow_new_groups", "ordered_consider_new_groups",
    "ground_state_spin", "ground_state_s2", "ground_state_s2_residual",
    "ground_state_multiplicity", "ground_state_is_singlet", "fci_residual", "max_sector_coupling",
    "report_particle_number", "report_particle_variance", "report_sector_weight",
    "cov_particle_number", "cov_particle_variance", "cov_sector_weight",
    "cov_s2", "cov_s2_residual", "hamiltonian_runtime_s", "reference_runtime_s",
    "fci_reference_runtime_s", "cov_builder", "context_runtime_s", "ics_bridge_runtime_s",
    "VarSI-R_moves", "VarSI-OR_moves",
] + [name + "_stage_s" for name in METHODS] + [name + "_runtime_s" for name in METHODS] + METHODS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--type", choices=["standard"], default="standard")
    parser.add_argument("--report-wfn", choices=["FCI"], default="FCI")
    parser.add_argument("--condition", choices=["fc", "qwc"], default="fc")
    parser.add_argument("--max-sweeps", type=int, default=100)
    parser.add_argument("--allow-new-groups", action="store_true")
    parser.add_argument("--ordered-consider-new-groups", action="store_true")
    parser.add_argument("--cov-workers", type=int, default=fast.default_cov_workers(),
                        help="Pauli action workers, or BLAS threads for blocked real actions.")
    parser.add_argument("--cov-chunksize", type=int, default=fast.DEFAULT_COVARIANCE_CHUNKSIZE)
    parser.add_argument("--cov-blas-threads", type=int,
                        help="Override BLAS threads during covariance construction.")
    parser.add_argument("--serial-cov-dict", action="store_true")
    parser.add_argument("--pyscf-threads", type=int, default=1)
    parser.add_argument("--mappings", nargs="+", type=str.upper, choices=hv.MAPPINGS, default=hv.MAPPINGS)
    parser.add_argument("--molecule-filter")
    parser.add_argument("--molecule-filter-contains")
    parser.add_argument("--geometry-filter")
    parser.add_argument("--basis-filter")
    parser.add_argument("--limit", type=int, help="Limit the number of paper entries, counting each mapping separately.")
    parser.add_argument("--max-terms", type=int)
    parser.add_argument("--fci-max-qubits", type=int, default=20,
                        help="Record a failure above this size. Never substitute an approximate state.")
    parser.add_argument("--output-dir", type=Path, default=Path("molecular_benchmark_results"))
    parser.add_argument("--print-groups", action="store_true")
    parser.add_argument("--skip-failed", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Stop after recording a failed case.")
    args = parser.parse_args(argv)
    for flag in ("max_sweeps", "cov_workers", "cov_chunksize", "cov_blas_threads",
                 "pyscf_threads", "limit", "max_terms", "fci_max_qubits"):
        value = getattr(args, flag)
        if value is not None and value < 1:
            parser.error(f"--{flag.replace('_', '-')} must be positive")
    args.mappings = tuple(dict.fromkeys(args.mappings))
    if args.serial_cov_dict:
        args.cov_workers = args.cov_blas_threads = 1
    return args


def paper_specs(args):
    """Apply the entry limit after selecting the paper's STO-3G models."""
    filters = argparse.Namespace(**vars(args))
    filters.limit = None
    selected = []
    for spec in runner.discover_specs(filters):
        if spec.basis_label != "sto-3g":
            continue
        if spec.molecule in PAPER_BOTH_CORE_SETTINGS:
            selected.append(spec)
        elif spec.frozen_core and spec.molecule in PAPER_FROZEN_ONLY:
            selected.append(spec)
        elif (spec.molecule in {"H4", "H6", "H8"} and not spec.frozen_core
              and spec.geometry_label in PAPER_CHAIN_GEOMETRIES):
            selected.append(spec)
    return selected[:args.limit]


def paper_references(spec):
    """Tables IV and V exclude ions, triplet NH and quintet frozen-core B2."""
    if spec.charge != 0 or spec.molecule in {"NH", "B2"}:
        return ("FCI",)
    return REFERENCES


@dataclass
class Sector:
    """PySCF determinant addresses, their JW indices and orbital reordering signs."""
    indices: np.ndarray
    phases: np.ndarray
    electrons: int
    orbitals: int

    @classmethod
    def from_hamiltonian(cls, built):
        n, ne = built.n_orbitals, built.n_electrons
        active = built.tequila_mol.integral_manager.active_space
        total = hv.formula_electrons(built.spec.molecule) - built.spec.charge
        expected = total - 2 * len(active.frozen_reference_orbitals)
        if ne != expected or ne % 2 or built.n_qubits != 2*n or built.pyscf_mol.nelec != (ne//2, ne//2):
            raise ValueError(f"Inconsistent standard active space: expected {expected} electrons, "
                             f"got {ne} in {built.n_qubits} qubits")
        # All standard Hamiltonians conserve spin and have even N. Every possible
        # integer total spin has an M_S=0 component, including triplets and quintets.
        strings = cistring.make_strings(range(n), ne // 2)
        alpha = np.array([runner.alpha_beta_string_to_qubit_index(a, 0, n, "JW") for a in strings])
        indices = alpha[:, None] | (alpha[None, :] >> 1)
        phases = np.array([[runner.alpha_beta_reordering_phase(a, b, n) for b in strings]
                           for a in strings], dtype=np.int8)
        return cls(indices, phases, ne, n)

    def diagnostics(self, state, permutation):
        # permutation[j] is the encoded basis index of JW determinant j.
        jw = state if permutation is None else state[permutation]
        if jw.shape != (1 << (2*self.orbitals),) or not np.isclose(np.linalg.norm(jw), 1, rtol=0, atol=1e-10):
            raise ValueError("Invalid qubit reference dimension or normalization")
        occupied = np.flatnonzero(jw)
        probabilities = np.abs(jw[occupied])**2
        numbers = np.fromiter((int(i).bit_count() for i in occupied), dtype=int)
        mean = float(probabilities @ numbers)
        variance = float(probabilities @ (numbers - mean)**2)
        weight = float(probabilities[numbers == self.electrons].sum())
        if abs(mean - self.electrons) > 1e-8 or variance > 1e-10 or weight < 1 - 1e-10:
            raise ValueError(f"Expected N={self.electrons}, got <N>={mean}, Var(N)={variance}, weight={weight}")
        vector = jw[self.indices] * self.phases
        if abs(np.linalg.norm(vector) - 1) > 1e-10:
            raise ValueError("Reference has support outside the M_S=0 basis")
        action = spin_op.contract_ss(vector, self.orbitals, self.electrons)
        s2 = float(np.vdot(vector, action).real)
        residual = float(np.linalg.norm(action - s2 * vector))
        return dict(particle_number=mean, particle_variance=variance, sector_weight=weight,
                    s2=s2, s2_residual=residual)


def ground_spin(diagnostics):
    """Only assign a multiplicity if the state is an S² eigenvector."""
    s2 = diagnostics["s2"]
    spin = round((math.sqrt(1 + 4 * max(0, s2)) - 1) / 2)
    resolved = diagnostics["s2_residual"] < 1e-6 and abs(s2 - spin*(spin + 1)) < 1e-6
    multiplicity = 2*spin + 1
    label = {1: "singlet", 3: "triplet", 5: "quintet", 7: "septet"}.get(
        multiplicity, f"multiplicity{multiplicity}")
    return dict(ground_state_spin=label if resolved else "unresolved",
                ground_state_s2=s2, ground_state_s2_residual=diagnostics["s2_residual"],
                ground_state_multiplicity=multiplicity if resolved else "",
                ground_state_is_singlet=resolved and spin == 0)


def masks(word, n):
    x = sum(1 << (n-1-i) for i, p in word if p in "XY")
    z = sum(1 << (n-1-i) for i, p in word if p in "YZ")
    return x, z


def parity_signs(n):
    signs = np.ones(1 << n, dtype=np.int8)
    for bit in range(n):
        signs[1 << bit:2 << bit] = -signs[:1 << bit]
    return signs


def sector_matrix(built, sector):
    """Assemble the actual qubit Hamiltonian directly in the required determinant basis."""
    n = built.n_qubits
    basis = sector.indices.ravel()
    lookup = np.full(1 << n, -1, dtype=np.int32)
    lookup[basis] = np.arange(len(basis))
    signs = parity_signs(n)
    by_flip = defaultdict(list)
    for word, coeff in built.qubit_operator.terms.items():
        x, z = masks(word, n)
        factor = complex(coeff) * 1j**((x & z).bit_count())
        if abs(factor.imag) > 1e-12:
            raise ValueError("Expected a real, spin-free molecular Hamiltonian")
        by_flip[x].append((z, factor.real))

    rows, cols, values = [], [], []
    max_coupling = 0.0
    for x, terms in by_flip.items():
        amplitudes = np.zeros(len(basis))
        for z, factor in terms:
            amplitudes += factor * signs[basis & z]
        dest = lookup[basis ^ x]
        # Small imbalances between mapped coefficients can leave nonzero
        # off-sector elements (e.g. Be2). Record these separately from the
        # residual of the projected eigenproblem. Never mix charge sectors.
        max_coupling = max(max_coupling, np.max(np.abs(amplitudes[dest < 0]), initial=0.0))
        keep = (dest >= 0) & (amplitudes != 0)
        rows.append(dest[keep])
        cols.append(np.flatnonzero(keep).astype(np.int32))
        values.append(amplitudes[keep])
    if max_coupling > 1e-7:
        raise ValueError(f"Unexpected coupling outside the target sector: {max_coupling}")
    matrix = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(len(basis), len(basis)))
    return matrix, max_coupling


def fci_reference(built, sector):
    matrix, max_coupling = sector_matrix(built, sector)
    if matrix.shape[0] <= 4:
        energies, vectors = np.linalg.eigh(matrix.toarray())
    else:
        # A deterministic generic start avoids restricting the solve to HF symmetry.
        start = np.random.default_rng(0).standard_normal(matrix.shape[0])
        energies, vectors = eigsh(matrix, k=1, which="SA", v0=start, tol=1e-13)
    energy, vector = float(energies[0]), vectors[:, 0]
    residual = float(np.linalg.norm(matrix @ vector - energy * vector))
    if not np.isfinite(residual) or residual > 1e-8:
        raise RuntimeError(f"FCI eigenpair residual {residual} is too large")
    state = np.zeros(1 << built.n_qubits)
    state[sector.indices.ravel()] = vector
    return energy, state, residual, max_coupling


def cisd_reference(built, sector):
    # This PySCF mean field already contains the active MO integrals and frozen-core shift.
    solver = ci.RCISD(built.mean_field)
    solver.kernel()
    if not solver.converged:
        raise RuntimeError("PySCF RCISD did not converge")
    vector = solver.to_fcivec(solver.ci)
    state = np.zeros(1 << built.n_qubits)
    state[sector.indices] = vector * sector.phases
    return float(solver.e_tot), state


def hf_reference(built, sector):
    occupation = built.mean_field.mo_occ
    if not np.all(np.isin(occupation, (0, 2))) or occupation.sum() != sector.electrons:
        raise ValueError("Invalid PySCF RHF occupation numbers")
    bits = np.repeat(occupation == 2, 2).astype(int)
    if not np.array_equal(bits, built.tequila_mol._reference_state()):
        raise ValueError("PySCF and Tequila disagree on active HF occupations")
    state = np.zeros(1 << built.n_qubits)
    state[runner.occupation_to_index(bits)] = 1
    energy = built.mean_field.energy_tot(dm=built.mean_field.make_rdm1())
    return float(energy), state


def binary_permutation(encoder):
    """Lookup table for a linear operation on MSB-first binary strings."""
    n = len(encoder)
    indices = np.zeros(1 << n, dtype=np.int64)
    for i, column in enumerate(encoder.T[::-1]):
        indices[1 << i:2 << i] = indices[:1 << i] ^ runner.occupation_to_index(column)
    return indices


def bk_from_jw(operator, n):
    """Transport JW terms in source order, including the signs of the mapped Pauli words."""
    encoder = bravyi_kitaev_code(n).encoder.toarray().astype(int)
    # The BK encoder is unit triangular. Its integer inverse reduces to the GF(2) inverse.
    inverse = np.rint(np.linalg.inv(encoder)).astype(int) % 2
    if not np.array_equal((encoder @ inverse) % 2, np.eye(n)):
        raise ValueError("Invalid BK encoder inverse")
    xmap = binary_permutation(encoder)
    zmap = binary_permutation(inverse.T)
    result = QubitOperator()
    for word, coefficient in operator.terms.items():
        x, z = masks(word, n)
        a, b = int(xmap[x]), int(zmap[z])
        phase = 1j**((x & z).bit_count() - (a & b).bit_count())
        mapped = []
        for i in range(n):
            bit = 1 << (n-1-i)
            if (a | b) & bit:
                mapped.append((i, "Y" if (a & b) & bit else "X" if a & bit else "Z"))
        result.terms[tuple(mapped)] = phase.real * coefficient
    return result, xmap


def blocked_covariances(terms, state, n):
    """Accumulate the fast action Gram matrix without an n_terms × 2**n allocation.

    The input states and Pauli actions here are real. Each output block includes
    *all* reachable basis strings, including those outside the FCI sector.
    """
    signs = parity_signs(n)
    actions = []
    for term in terms:
        x, z = masks(term.pauli_tuple, n)
        phase = 1j**((x & z).bit_count())
        if phase.imag:
            raise ValueError("Expected real Pauli actions")
        actions.append((x, z, phase.real))

    # Avoid traversing the entire register for a sparse determinant expansion.
    support = np.flatnonzero(state)
    if len(support) * len(terms) < 2**n:
        outputs = np.unique(np.concatenate([support ^ x for x in {a[0] for a in actions}]))
    else:
        outputs = np.arange(2**n)
    singles = np.zeros(len(terms))
    gram = np.zeros((len(terms), len(terms)))
    width = max(1, (128 << 20) // (len(terms) * 8))
    for start in range(0, len(outputs), width):
        block = outputs[start:start + width]
        rows = np.empty((len(terms), len(block)))
        for i, (x, z, phase) in enumerate(actions):
            source = block ^ x
            rows[i] = phase * signs[source & z] * state[source]
        singles += rows @ state[block]
        gram += rows @ rows.T
    means = {term.index: fast.clean_complex(value) for term, value in zip(terms, singles)}
    covariances = {}
    for i, left in enumerate(terms):
        for j in range(i, len(terms)):
            right = terms[j]
            if fast.terms_fully_commute(left, right):
                covariances[left.index, right.index] = fast.clean_complex(
                    gram[i, j] - means[left.index] * means[right.index]
                )
    return covariances, means


def build_covariances(terms, all_terms, state, energy, args):
    n = len(terms[0].ops)
    start = time.perf_counter()
    # Tequila's dense wavefunction iterator omits amplitudes <= 1e-6.
    # Preserve small amplitudes above the fast dictionary's cleanup tolerance.
    magnitude = np.abs(state)
    blocked = len(terms) * state.size * 16 > (256 << 20) or np.any(
        (magnitude > 1e-12) & (magnitude <= 1e-6)
    )
    blas_threads = args.cov_blas_threads or (args.cov_workers if blocked else 1)
    with threadpool_limits(limits=blas_threads):
        if blocked:
            cov, singles = blocked_covariances(terms, state, n)
        else:
            cov, singles = fast.build_covariance_dictionary(
                terms, state, n, args.cov_workers, args.cov_chunksize)
    elapsed = time.perf_counter() - start
    measured = fast.hamiltonian_expectation(all_terms, singles)
    if not np.isfinite(measured) or abs(measured - energy) > 1e-7:
        raise ValueError(f"Expectation {measured} differs from reference energy {energy}")
    return cov, elapsed, "fast-blocked" if blocked else "fast"


def real_covariance(value):
    if not math.isfinite(value.imag) or abs(value.imag) > 1e-9 or not math.isfinite(value.real):
        raise ValueError(f"Expected a real scaled covariance, got {value}")
    return float(value.real)


def base_methods(row, args, terms, cov):
    # Like run_varsi_main_loaded_fast.py, retain small positive intermediate
    # variances. Zeroing them before subsequent subtractions breaks H6 HF.
    # Scope the numerical policy to the serial grouping calls in this driver.
    original_real, original_variance = fast.clean_real, fast.clean_variance
    try:
        fast.clean_real = real_covariance
        fast.clean_variance = fast.clean_report_variance
        start = time.perf_counter()
        context = fast.build_fast_context(terms, cov, args.condition)
        row["context_runtime_s"] = time.perf_counter() - start
        return fast.run_fast_varsi_methods(context, args)
    finally:
        fast.clean_real, fast.clean_variance = original_real, original_variance


def split_fluctuating_groups(initial, ics_cov, condition):
    """Keep deterministic FCI/CISD fragments out of the inverse-shot ICS equations."""
    if not initial:
        raise ValueError("ICS requires at least one seed group")
    active = []
    for i, group in enumerate(initial):
        # Recompute from the seed coefficients, not the incremental refinement
        # cache. A cancellation can leave a positive residual at roundoff scale.
        scale = sum(math.sqrt(runner.single_term_variance(t, ics_cov)) for t in group)
        variance = runner.group_variance(group, ics_cov)
        if not math.isfinite(variance) or not math.isfinite(scale):
            raise ValueError(f"Non-finite variance in ICS seed group {i}")
        if variance > np.finfo(float).eps * scale**2:
            active.append(i)

    if not active:
        # All allocations have the same zero cost. Keep the Hamiltonian intact.
        return initial, np.full(len(initial), 1.0 / len(initial))
    split, weights = fast.iterative_coefficient_splitting_from_groups(
        [initial[i] for i in active], ics_cov, condition=condition)
    if len(split) != len(active) or len(weights) != len(active):
        raise ValueError("ICS changed the number of active groups")
    groups = list(initial)
    ratios = np.zeros(len(initial))
    for i, group, weight in zip(active, split, weights):
        groups[i] = group
        ratios[i] = weight
    return groups, ratios


def ics_methods(bases, binary, pauli, cov, ics_cov, condition, *, hf):
    """Split the coefficients, then validate the full groups including fixed terms."""
    results, failures = list(bases), []
    for base in bases:
        method = base.method + "-ICS"
        initial = fast.pauli_groups_to_binary_groups(base.groups, binary)
        start = time.perf_counter()
        try:
            if hf:
                output, ratios = runner.hf_ics_from_groups(initial, ics_cov, condition)
            else:
                output, ratios = split_fluctuating_groups(initial, ics_cov, condition)
            seconds = time.perf_counter() - start
            groups = fast.binary_groups_to_pauli_groups(output, pauli)
            fast.validate_ics_groups(groups, pauli, condition)
            results.append(fast.make_ics_result(method, groups, cov, ratios, seconds))
        except Exception as exc:
            failures.append(dict(method=method, runtime_s=time.perf_counter() - start, error=error_text(exc)))
    return results, failures


def run_methods(row, args, hamiltonian, terms, cov, fci_cov, si_seed):
    bases = base_methods(row, args, terms, cov)
    # Time native SI for each optimization state while checking exact membership
    # and term order against the FCI baseline.
    if si_seed is not None and bases[0].groups != si_seed.groups:
        raise RuntimeError("SI partition changed between covariance states")
    start = time.perf_counter()
    binary, pauli, ics_cov = fast.build_ics_bridge(hamiltonian, terms, cov)
    row["ics_bridge_runtime_s"] = time.perf_counter() - start
    results, failures = ics_methods(bases, binary, pauli, cov, ics_cov, args.condition,
                                    hf=row["cov_wfn"] == "HF")
    parents = {"VarSI-R": "SI", "VarSI-OR": "VarSI-O"}
    stages = {result.method: result.runtime_s for result in results}
    stages.update({failure["method"]: failure["runtime_s"] for failure in failures})
    for method in METHODS:
        base = method.removesuffix("-ICS")
        # Standalone time includes every prerequisite once. Stage time measures
        # only the last operation and excludes shared setup and FCI scoring.
        row[method + "_stage_s"] = stages[method]
        row[method + "_runtime_s"] = (
            stages[base] + stages.get(parents.get(base), 0)
            + (stages[method] if method != base else 0)
        )
    for result in results:
        variances = fast.group_variances_from_covariances(result.groups, fci_cov)
        cost = fast.eps_sq_m_from_variances(variances)
        if not math.isfinite(cost):
            raise ValueError(f"Non-finite {result.method} FCI cost")
        row[result.method] = cost
        if result.accepted_moves is not None:
            row[result.method + "_moves"] = result.accepted_moves
        if args.print_groups:
            fast.print_group_contents(result)
    if failures:
        row["status"] = "partial"
        row["error"] = " | ".join(f"{f['method']}: {f['error']}" for f in failures)
    else:
        row["status"] = "ok"
    return si_seed if si_seed is not None else bases[0]


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def new_rows(spec, args, run_id):
    return {
        method: dict(runner.base_row(spec), run_id=run_id, status="failed", error="",
                     condition=args.condition, max_sweeps=args.max_sweeps, cov_wfn=method,
                     report_wfn="FCI", allow_new_groups=args.allow_new_groups,
                     ordered_consider_new_groups=args.ordered_consider_new_groups)
        for method in paper_references(spec)
    }


def run_mapping(rows, args, built, sector, references, mapping):
    if mapping == "JW":
        operator, permutation = built.qubit_operator, None
    else:
        operator, permutation = bk_from_jw(built.qubit_operator, built.n_qubits)
    hamiltonian = QubitHamiltonian.from_openfermion(operator)
    # The fast dictionary uses increasing indices as keys. Reindex after
    # restoring the common insertion order so coefficient ties agree.
    ordered = sorted(fast.make_terms(operator, built.n_qubits), key=lambda term: term.source_order)
    all_terms = [replace(term, index=i) for i, term in enumerate(ordered)]
    terms = [term for term in all_terms if term.pauli_tuple]
    if len(terms) != built.n_terms:
        raise ValueError("Mapped Hamiltonian term count changed")

    fci_cov = si_seed = None
    common = {}
    for name, row in rows.items():
        start = time.perf_counter()
        row.update(common)
        try:
            reference = references[name]
            if isinstance(reference, Exception):
                raise reference
            energy, jw, elapsed = reference
            state = jw
            if permutation is not None:
                state = np.empty_like(jw)
                state[permutation] = jw
            diagnostics = sector.diagnostics(state, permutation)
            row.update(cov_wfn_energy=energy, reference_runtime_s=elapsed)
            row.update({"cov_" + k: v for k, v in diagnostics.items()})
            if name == "FCI":
                common.update(ground_spin(diagnostics), report_wfn_energy=energy, fci_reference_runtime_s=elapsed)
                for key in ("particle_number", "particle_variance", "sector_weight"):
                    common["report_" + key] = diagnostics[key]
                row.update(common)
                print(f"FCI E={energy:.12g}  N={diagnostics['particle_number']:.8g}  "
                      f"S²={diagnostics['s2']:.8g}  {row['ground_state_spin']}", flush=True)

            cov, seconds, builder = build_covariances(terms, all_terms, state, energy, args)
            row.update(cov_entries=len(cov), cov_runtime_s=seconds, cov_builder=builder)
            if name == "FCI":
                fci_cov = cov
                # The FCI build is timed once and the same duration is referenced in all files.
                common.update(report_cov_entries=len(cov), report_cov_runtime_s=seconds)
                row.update(common)
            print(f"{mapping} {name} covariance entries={len(cov)} time={seconds:.6g}s", flush=True)
            si_seed = run_methods(row, args, hamiltonian, terms, cov, fci_cov, si_seed)
            del cov
        except Exception as exc:
            row.update(status="failed", error=error_text(exc))
            traceback.print_exc()
            if name == "FCI" and fci_cov is None:
                reason = f"FCI reporting unavailable. {row['error']}"
                for other in rows.values():
                    other.update(common, error=reason)
                break
        finally:
            row["runtime_total_s"] = time.perf_counter() - start


def run_model(specs, args):
    """One electronic structure build and one solve per state, shared by all requested mappings."""
    run_id = uuid4().hex
    output = {s.entry_id: new_rows(s, args, run_id) for s in specs}
    rows = [row for group in output.values() for row in group.values()]
    try:
        start = time.perf_counter()
        built = hv.build_all_electron_hamiltonian(replace(specs[0], mapping="JW"))
        duration = time.perf_counter() - start
        for row in rows:
            row.update(n_qubits=built.n_qubits, n_terms=built.n_terms, one_norm=built.one_norm,
                       active_electrons=built.n_electrons, hamiltonian_runtime_s=duration)
        if built.n_qubits > args.fci_max_qubits:
            raise MemoryError(f"{built.n_qubits} qubits exceeds --fci-max-qubits {args.fci_max_qubits}")
        if args.max_terms is not None and built.n_terms > args.max_terms:
            raise ValueError(f"{built.n_terms} terms exceeds --max-terms {args.max_terms}")
        sector = Sector.from_hamiltonian(built)
        (energy, state, residual, coupling), elapsed = runner.timed_call(fci_reference, built, sector)
        references = {"FCI": (energy, state, elapsed)}
        for row in rows:
            row.update(fci_residual=residual, max_sector_coupling=coupling)
        for name, builder in (("CISD", cisd_reference), ("HF", hf_reference)):
            if name not in output[specs[0].entry_id]:
                continue
            try:
                (energy, state), elapsed = runner.timed_call(builder, built, sector)
                references[name] = (energy, state, elapsed)
            except Exception as exc:
                references[name] = exc
    except Exception as exc:
        traceback.print_exc()
        for row in rows:
            row["error"] = error_text(exc)
        return output

    for spec in specs:
        try:
            run_mapping(output[spec.entry_id], args, built, sector, references, spec.mapping)
        except Exception as exc:
            traceback.print_exc()
            for row in output[spec.entry_id].values():
                row.update(status="failed", error=error_text(exc))
    return output


def read_csv(path, name, args):
    if not path.exists() or not path.stat().st_size:
        return {}
    with path.open(newline="") as handle:
        records = csv.DictReader(handle)
        if records.fieldnames != FIELDS:
            raise ValueError(f"Incompatible CSV header in {path}. Use a different --output-dir.")
        rows = {}
        for row in records:
            if (row["cov_wfn"] != name or row["report_wfn"] != "FCI"
                    or any(row[key] != str(getattr(args, key)) for key in
                           ("condition", "max_sweeps", "allow_new_groups", "ordered_consider_new_groups"))):
                raise ValueError(f"Different scientific settings in {path}. Use a different --output-dir.")
            rows[row["entry_id"]] = row
    return rows


def save_csv(path, rows):
    """Replace one complete CSV so retries cannot leave duplicate entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for row in rows.values():
                writer.writerow({k: runner.format_float(v) if isinstance(v, float) else v
                                 for k, v in row.items()})
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def recorded(specs, data, skip_failed):
    rows = [data[name].get(spec.entry_id) for spec in specs for name in paper_references(spec)]
    if not all(rows) or len({r["run_id"] for r in rows}) != 1:
        return False
    return all((skip_failed and r["status"] in ("failed", "partial")) or
               (r["status"] == "ok" and all(r[m] and r[m + "_runtime_s"] for m in METHODS))
               for r in rows)


def main(argv=None):
    args = parse_args(argv)
    lib.num_threads(args.pyscf_threads)
    paths = {name: args.output_dir / (
        f"varsi_all_electron_standard_{name}_{args.condition}_sweeps{args.max_sweeps}.csv"
    ) for name in REFERENCES}
    data = {name: read_csv(path, name, args) for name, path in paths.items()}
    models = defaultdict(list)
    selected_specs = paper_specs(args)
    for spec in selected_specs:
        models[replace(spec, mapping="JW")].append(spec)
    if not models:
        raise SystemExit("No molecular benchmark entries from supplementary Table III match the filters.")
    for name, path in paths.items():
        print(f"{name} results: {path}", flush=True)
    print(f"Selected {len(models)} models, {sum(map(len, models.values()))} mapped entries.", flush=True)
    for i, specs in enumerate(models.values(), 1):
        if recorded(specs, data, args.skip_failed):
            print(f"Skipping recorded model {i}/{len(models)}: {specs[0].entry_id}", flush=True)
            continue
        print(f"Starting model {i}/{len(models)}: {specs[0].entry_id}", flush=True)
        # Tequila writes intermediate HDF5 files using molecule-based filenames.
        with tempfile.TemporaryDirectory() as workdir:
            original = Path.cwd()
            try:
                os.chdir(workdir)
                with threadpool_limits(limits=args.pyscf_threads):
                    output = run_model(specs, args)
            finally:
                os.chdir(original)
        incomplete = []
        for entry_id, rows in output.items():
            for name, row in rows.items():
                data[name][entry_id] = row
                if row["status"] != "ok":
                    incomplete.append(f"{entry_id} {name}: {row['error']}")
                else:
                    print(f"{row['mapping']} {name} SI={row['SI']:.12g} SI-ICS={row['SI-ICS']:.12g}",
                          flush=True)
        for name, path in paths.items():
            save_csv(path, data[name])
        if incomplete:
            print("\n".join(incomplete), file=sys.stderr, flush=True)
            if args.strict:
                raise RuntimeError(incomplete[0])
    for name, table in data.items():
        selected = [table[s.entry_id] for s in selected_specs if name in paper_references(s)]
        complete = sum(row["status"] == "ok" for row in selected)
        print(f"{name} complete: {complete}/{len(selected)}", flush=True)


if __name__ == "__main__":
    main()
