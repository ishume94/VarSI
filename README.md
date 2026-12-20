# VarSI: Reducing quantum measurements in qubit-based overlapping grouping methods for quantum energy estimation through better initializations.

[![arXiv](https://img.shields.io/badge/arXiv-2607.02794-b31b1b.svg)](https://arxiv.org/abs/2607.02794)

Scripts for reproducing the paper's main table, frozen core and all-electron molecular results, comparing SI, VarSI-G/O/R/OR, and their ICS initializations.

## Citation

```bibtex
@misc{huidobromeezs2026reducingquantummeasurementsqubitbased,
  title={Reducing quantum measurements in qubit-based overlapping grouping methods for quantum energy estimation through better initializations},
  author={Isaac L. Huidobro-Meezs and Rodrigo A. Vargas-Hernández},
  year={2026},
  eprint={2607.02794},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2607.02794},
}
```

## Installation

Create and activate an environment first, for example with Conda:

```bash
conda create -n varsi
conda activate varsi
```

Then install [GFlow-VQE / GFlowNets-MOpt](https://github.com/ChemAI-Lab/GFlowNets-MOpt) and its dependencies in this environment, following that library's installation instructions.

```bash
git clone https://github.com/ChemAI-Lab/GFlowNets-MOpt.git
cd GFlowNets-MOpt
python -m pip install -e .
python -m pip install threadpoolctl
```

`threadpoolctl` enables the batch runners' BLAS/OpenMP thread limits during covariance calculations.

Run the commands below from the VarSI repository root. Keep the repository layout intact so the runners in `scripts/` can import the shared modules.

## Examples

[VarSI.py](VarSI.py) and [fast_VarSI.py](fast_VarSI.py) run Hamiltonians provided by GFlow-VQE:

```bash
python VarSI.py H4 --wfn CISD --cov-workers 16
python fast_VarSI.py H4 --wfn CISD --cov-workers 16
```

The fast version supports `H2`, `LiH`, `MgO`, `SiO`, `N2`, `H4`, `H6`, `BeH2`, `H2O`, `H2Os`, and `NH3` with Jordan–Wigner mapping. Pass any of these names in place of `H4`.

These GFlow-VQE Hamiltonians use 1 Å bond lengths (nearest-neighbor spacing for hydrogen chains), except `MgO` (1.75 Å), `SiO` (1.5 Å), and `H2Os` (O–H bonds of 1.5 Å). The paper runners define their own geometries; in particular, the paper's stretched H2O uses 2.2 Å.

### External-library interface notebook

[Example_Interface_external.ipynb](Example_Interface_external.ipynb) demonstrates how to connect the fast VarSI implementation to Hamiltonians generated with Tequila, PennyLane, and OpenFermion. Each section constructs frozen-core BH at 1.232 Å in STO-3G with the Jordan–Wigner mapping, builds the covariance dictionaries, and obtains both non-overlapping VarSI and overlapping ICS groupings.

Exact covariances are used for grouping and reporting by default. To build the groupings with CISD covariances instead, uncomment the indicated `CISD` method line in the corresponding library section; reported results continue to use exact covariances. Run the notebook with the same Python environment used for VarSI, for example with `jupyter lab Example_Interface_external.ipynb`.

## Reproducing the main table

Use [scripts/run_varsi_main.py](scripts/run_varsi_main.py) for the paper geometries, with CISD covariances, FCI reporting, STO-3G, and fully commuting groups:

```bash
python -u scripts/run_varsi_main.py --wfn CISD --report-wfn FCI --condition fc \
    --max-sweeps 100 --cov-workers 48 \
    --output-csv main_varsi_results/varsi_main_cisd_fc_sweeps100.csv \
    > varsi_main_cisd_fc_sweeps100.out 2>&1
```

Both JW and BK mappings run by default. For the 500-sweep results, change `--max-sweeps` to `500` and replace `sweeps100` with `sweeps500` in both the CSV and `.out` filenames.

**The main-table NH3 row uses the loaded Hamiltonian** in `ham_lib/nh3_fer.bin`. Replace the generated NH3 results from the batch runner with those from [VarSI_loaded.py](VarSI_loaded.py) or [fast_VarSI_loaded.py](fast_VarSI_loaded.py):

```bash
python VarSI_loaded.py nh3 --tf both --wfn CISD --report-wfn FCI --max-sweeps 100
```

Substitute `fast_VarSI_loaded.py` for the fast version. Repeat with `--max-sweeps 500` for the corresponding NH3 results.

For a single fast workflow that uses the provided loaded fermionic Hamiltonians for every equilibrium main-table system, use [scripts/run_varsi_main_loaded_fast.py](scripts/run_varsi_main_loaded_fast.py). It loads LiH, BeH2, H2O, and NH3 from `ham_lib`, generates only the stretched BeH2 and H2O Hamiltonians, and records both the 100- and 500-sweep results:

```bash
python -u scripts/run_varsi_main_loaded_fast.py \
    --prefix . \
    --output-csv main_varsi_results/varsi_main_loaded_fast.csv \
    --continue-on-error
```

The runner uses all available processors by default, constructs the groupings with CISD covariances, and evaluates the reported values with FCI covariances. Using the serialized equilibrium Hamiltonians avoids reproducibility issues from orbital-phase choices and small numerical discrepancies in regenerated Pauli coefficients. Although these changes leave the molecular energies unchanged within numerical precision, they can alter tie-sensitive grouping and refinement paths.

## Reproducing the all-electron and frozen-core results

Use [scripts/run_molecular_benchmark.py](scripts/run_molecular_benchmark.py) to reproduce **Tables III–V of the supplementary material**. By default, the driver runs only the models in those tables, with both Jordan–Wigner (JW) and Bravyi–Kitaev (BK) mappings and up to 100 refinement sweeps under full commutativity.

```bash
python -u scripts/run_molecular_benchmark.py
```

The driver builds each STO-3G model once and checks that the SI partition agrees across covariance references within each mapping. It solves for the FCI ground state at fixed electron number and zero spin projection. All reported costs use FCI variances and optimal shot allocation. Across independent runs, small numerical differences can change the order of nearly tied greedy insertions and the resulting costs.

Table III covers 37 models. Tables IV and V use the 28 neutral singlet models, excluding the ions, both NH models and frozen-core B2. The driver selects these subsets automatically and writes three CSVs in `molecular_benchmark_results/`.

| SM table | Optimization covariances | CSV | Expected rows |
| --- | --- | --- | ---: |
| III | FCI | `varsi_all_electron_standard_FCI_fc_sweeps100.csv` | 74 |
| IV | CISD | `varsi_all_electron_standard_CISD_fc_sweeps100.csv` | 56 |
| V | Restricted Hartree–Fock (RHF) | `varsi_all_electron_standard_HF_fc_sweeps100.csv` | 56 |

Check `status=ok` for complete results and use `entry_id` to match rows across files. For Table III, `report_particle_number` gives the active electron count and `ground_state_s2` gives the expectation value of total spin squared.

Rerunning the same command skips complete models and retries incomplete models for their applicable references. Existing CSV rows are preserved, so use a fresh `--output-dir` if an earlier run included systems outside the paper.

## Main options

| Option | Purpose |
| --- | --- |
| `--wfn` | Select `FCI`, `CISD` or `HF` in single-reference runners. `run_varsi_main.py` also accepts `CCSD`. The molecular benchmark selects the references automatically. |
| `--report-wfn FCI` | Evaluate final costs with FCI. Runners that accept `SAME` can also report with the optimization state. The molecular benchmark always reports with FCI. |
| `--condition fc` | Fully commuting groups (default); `qwc` selects qubit-wise commutativity. |
| `--max-sweeps N` | Refinement sweeps; default `100`. |
| `--mappings JW BK` | Batch mappings; loaded versions use `--tf both`, `jw`, or `bk`. |
| `--cov-workers N` | Set the number of covariance workers or, for blocked calculations, BLAS threads. |
| `--output-csv FILE` | Results file for the main-table runners. |
| `--output-dir DIR` | Directory for the three molecular benchmark CSVs. |

Each script's `--help` lists further options. Use a separate output file or directory when changing settings. Check the recorded reference states and failed methods before comparing results. The repository includes all Hamiltonian inputs needed for these two workflows.
