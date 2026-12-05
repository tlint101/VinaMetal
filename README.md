# Vina Metal

[![PyPI Version](https://img.shields.io/pypi/v/vina-metal.svg?label=vina-metal&color=blue)](https://pypi.org/project/vina-metal/)
[![Python Versions](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/tlint101/VinaMetal/main/pyproject.toml&logo=python&logoColor=white&color=blue)](https://pypi.org/project/vina-metal/)
[![macOS Apple Silicon](https://img.shields.io/badge/macOS%2013%2B-Apple%20Silicon%20%2F%20Metal-black.svg?logo=apple&logoColor=white)](https://github.com/tlint101/VinaMetal#installation-on-macos-apple-silicon)
[![License](https://img.shields.io/github/license/tlint101/VinaMetal.svg?color=blue)](https://github.com/tlint101/VinaMetal/blob/main/LICENSE)

Run AutoDock Vina on Apple Silicon GPU. This project accelerates AutoDock Vina molecular docking across batches using Metal.  


---

## Installation on macOS (Apple Silicon)

This exmaple uses **[uv](https://docs.astral.sh/uv/)** to manage `vina-metal`. You can replace uv to your Python manager of choice.

### Prerequisites
1. **Mac with an Apple Silicon chip** running **macOS 13 (Ventura) or newer**.
2. **Xcode Command Line Tools** *(full Xcode is not required)*:
   ```bash
   xcode-select --install
   ```

### Install

```bash
# From PyPI
uv add vina-metal

# Clone the repository from GitHub
git clone https://github.com/tlint101/VinaMetal.git
cd VinaMetal
uv sync
```

### Running the Tutorial Notebook

`uv sync` includes `jupyterlab` and `ipykernel` in the `dev` dependency group:

```bash
uv run jupyter lab tutorial/vina_metal.ipynb
```

> **PyCharm / VS Code users:** Select `.venv/bin/python` as your project/notebook Python interpreter to run [tutorial/vina_metal.ipynb](tutorial/vina_metal.ipynb) directly inside your IDE.

---

## Apple M4 Benchmarks

Tested on **Apple M4 Mac Mini (10 CPU cores, 10 GPU cores, 32 GB Unified Memory, macOS 26.7.3)**
with default settings (`exhaustiveness=8`, `20 × 20 × 20 Å` binding box, `n_poses=3`) against `conda-forge` CPU AutoDock Vina `1.2.7`:

**Preparation**
- Receptor prep: **1.47 s** (on CPU).
- Ligand prep: **29.21 s** for 2,100 drugs (`71.9 ligands/s` on 10-Core CPU).

![Docking Performance](benchmarks/performance.png)

| Optimizer | 2,100-Drug Time | Throughput (10 → 2,100 drugs) | Speedup vs. 1-Core CPU | Speedup vs. 10-Core CPU | 
| :--- | ---: | ---: | ---: | ---: |
| **`bfgs`** *(default)* | **4m 13s** | 2.5 → **8.3 lig/s** | **87.3×** | **43.0×** |
| **`rilc-bfgs`** *(fast screening)* | **2m 02s** | 4.9 → **17.2 lig/s** | **181.2×** | **89.3×** |

---

## Quickstart

### Python API (`VinaMetal` — 5-Step Workflow)

Further examples can be seen in [tutorial/vina_metal.ipynb](tutorial/vina_metal.ipynb):

```python
from vina_metal import VinaMetal

# Initialize Apple Metal GPU docking engine
vm = VinaMetal(optimizer="bfgs", seed=42)

# 1. Prepare receptor
vm.prep_receptor(receptor="XXX.pdb", savepath="XXX.pdbqt")

# 2. Prep library
prep_compounds = vm.prep_compound(
    input_df="XXX.csv",
    smi_col="SMILES Col",
    name_col="Molecule Name Col",
)
reference = vm.prep_crystal_lig(sdf_file="XXX.sdf")  # optional preparation

# 3. Get docking grid
centroid = vm.get_grid_centroid(sdf_file="XXX.sdf")

# 4. Dock
poses = vm.dock(
    receptor="6t41_NoLig_Prep.pdbqt",
    crystal_lig=reference,
    to_dock=prep_compounds,
    centroid=centroid,
    exhaustiveness=8,
    pose_number=3,
    grid_size=20,
)

# 5. Save docking poses
vm.save_dock_results(poses, sdf_savepath="docked_drugs.sdf")
```

### Command-Line Interface (`vina-metal`)

```bash
# Show VinaMetal GPU info
uv run vina-metal info

# Docking
uv run vina-metal \
  --receptor XXX.pdb \
  --smiles_csv XXX.csv \
  --smi_col SMILES --name_col "Molecule Name Col" \
  --autobox_ligand XXX.sdf \
  --optimizer rilc-bfgs --num_modes 3 --out XXX.sdf

# Or load all parameters from a YAML config file
uv run vina-metal --config config.yaml

# Any explicit CLI flag overrides the value in config.yaml
uv run vina-metal --config config.yaml --exhaustiveness 32 --out XXX.sdf
```

Every pose written to the combined `.sdf` includes the molecule title formatted as `{name}_{pose_rank}` alongside `SMILES`, `VINA RESULT` (kcal/mol), `POSE_RANK`, `RMSD_LB`, and `RMSD_UB`.

---

## Scoring Functions & Autoboxing

`VinaMetal` supports 6 built-in empirical scoring presets via `sf_name` (Python API) or `--scoring` (CLI / YAML):

| Preset | Uses Charges | Description |
| :--- | :---: | :--- |
| `vina` *(default)* | No | AutoDock Vina empirical scoring (`default` is an exact alias for `vina`). |
| `vinardo` | No | AutoDock Vina 1.2.7-compatible Vinardo ([Quiroga & Villarreal, *PLoS ONE* 2016](https://doi.org/10.1371/journal.pone.0155183)). |
| `ad4_scoring` | Yes | Clean-room SMINA AutoDock 4 terms: 6–12 vdW, 10–12 H-bond, AD4 desolvation, and electrostatics ([Huey et al., *JCC* 2007](https://doi.org/10.1002/jcc.20634); [Koes et al., *JCIM* 2013](https://doi.org/10.1021/ci300604z)). |
| `dkoes_scoring` | Yes | Clean-room SMINA `dkoes_scoring`: 4–8 vdW, H-bond, and AD4 desolvation ([Koes et al., *JCIM* 2013](https://doi.org/10.1021/ci300604z)). |
| `dkoes_fast` | No | Clean-room charge-free SMINA preset: 4–8 vdW and H-bond ([Koes et al., *JCIM* 2013](https://doi.org/10.1021/ci300604z)). |

### Hot-Switching & SMINA-Style Autoboxing

Switch scoring functions on an existing `VinaMetal` instance with `set_scoring_function()`. Passing `autobox_ligand` / `--autobox_ligand` (`.sdf` or `.pdbqt`) computes the ligand bounding box plus `autobox_add` padding on each side (`4.0 Å` default), automatically overwriting the `grid_size` or `--size_x/y/z`:

### Partial-Charge Notes
- **RDKit + Meeko vs. OpenBabel charges:** For charge-dependent presets (`ad4_scoring`, `dkoes_scoring`), preparing raw `.pdb`/`.sdf` files uses RDKit + Meeko (Gasteiger charges) rather than OpenBabel, which can cause minor score differences versus upstream `smina` on raw inputs. Pass identical pre-prepared `.pdbqt` files when benchmarking scoring-engine parity directly.
