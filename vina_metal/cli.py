"""Command-line interface for ``vina-metal`` (drop-in AutoDock Vina flags + batch SDF screening)."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import click
from click.core import ParameterSource

from vina_metal.dock import VinaMetal
from vina_metal.prep import (
    get_autobox,
    prep_compounds,
    prep_receptor,
    prep_sdf_ligand,
)
from vina_metal.scoring import SUPPORTED_SCORING_FUNCTIONS

_CONFIG_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "receptor",
        "ligand",
        "ligand_dir",
        "smiles_csv",
        "smi_col",
        "name_col",
        "limit",
        "autobox_ligand",
        "autobox_add",
        "center_x",
        "center_y",
        "center_z",
        "size_x",
        "size_y",
        "size_z",
        "exhaustiveness",
        "num_modes",
        "energy_range",
        "scoring",
        "optimizer",
        "seed",
        "score_only",
        "local_only",
        "out",
    }
)

_INPUT_PATH_KEYS: frozenset[str] = frozenset(
    {"receptor", "ligand", "ligand_dir", "smiles_csv", "autobox_ligand"}
)


def _load_config_callback(
    ctx: click.Context,
    _param: click.Parameter,
    value: Path | None,
) -> Path | None:
    """
    Populate Click's ``default_map`` from a YAML config file so CLI flags override config values.

    :param ctx: click.Context
        Active Click execution context whose ``default_map`` is updated.
    :param _param: click.Parameter
        Click option descriptor invoking this callback (unused).
    :param value: Path, optional
        Path to the YAML configuration file, or None if ``--config`` was not passed.
    :return: Path or None
        The validated config file path, or None if omitted.
    """
    if value is None:
        return None

    import yaml

    try:
        raw = yaml.safe_load(value.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise click.BadParameter(f"Failed to parse YAML config '{value}': {exc}") from exc

    if raw is None:
        return value
    if not isinstance(raw, dict):
        raise click.BadParameter(
            f"Config file '{value}' must be a YAML mapping of option names to values."
        )

    defaults: dict[str, object] = {}
    unknown: list[str] = []
    config_dir = value.parent

    for raw_key, raw_val in raw.items():
        key = str(raw_key).strip().replace("-", "_")
        if key not in _CONFIG_OPTION_KEYS:
            unknown.append(str(raw_key))
            continue
        if raw_val is None:
            continue
        if key in _INPUT_PATH_KEYS and isinstance(raw_val, str):
            candidate = Path(raw_val)
            if not candidate.is_absolute() and not candidate.exists():
                rel_to_cfg = config_dir / candidate
                if rel_to_cfg.exists():
                    raw_val = str(rel_to_cfg)
        defaults[key] = raw_val

    if unknown:
        raise click.BadParameter(
            f"Unknown config option(s) in '{value}': {', '.join(sorted(unknown))}"
        )

    existing = dict(ctx.default_map) if isinstance(ctx.default_map, dict) else {}
    existing.update(defaults)
    ctx.default_map = existing
    return value


@click.group(invoke_without_command=True)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    is_eager=True,
    expose_value=False,
    callback=_load_config_callback,
    help="YAML config file specifying CLI options (explicit CLI flags override config values).",
)
@click.option("--receptor", type=click.Path(exists=True, path_type=Path), help="Receptor .pdbqt, .pdb, or .pqr file.")
@click.option("--ligand", type=click.Path(exists=True, path_type=Path), help="Single ligand .pdbqt or .sdf file.")
@click.option("--ligand_dir", type=click.Path(exists=True, path_type=Path), help="Directory of .pdbqt ligands for batch GPU docking.")
@click.option("--smiles_csv", type=click.Path(exists=True, path_type=Path), help="CSV file with SMILES for in-memory prep + GPU batch docking.")
@click.option("--smi_col", default="SMILES", show_default=True, help="SMILES column name for --smiles_csv.")
@click.option("--name_col", default="ChEMBL ID", show_default=True, help="Compound ID column name for --smiles_csv.")
@click.option("--limit", type=int, default=None, help="Limit number of compounds read from --smiles_csv.")
@click.option("--autobox_ligand", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Co-crystal .sdf or .pdbqt file to compute box center and bounding-box size (+ --autobox_add on each side).")
@click.option("--autobox_add", type=float, default=4.0, show_default=True, help="Padding (A) added on each side of --autobox_ligand bounding box (overwrites default 20 A box).")
@click.option("--center_x", type=float, default=None, help="X coordinate of search box center.")
@click.option("--center_y", type=float, default=None, help="Y coordinate of search box center.")
@click.option("--center_z", type=float, default=None, help="Z coordinate of search box center.")
@click.option("--size_x", type=float, default=20.0, show_default=True, help="Search box X size (A).")
@click.option("--size_y", type=float, default=20.0, show_default=True, help="Search box Y size (A).")
@click.option("--size_z", type=float, default=20.0, show_default=True, help="Search box Z size (A).")
@click.option("--exhaustiveness", type=int, default=8, show_default=True, help="Global search exhaustiveness.")
@click.option("--num_modes", type=int, default=9, show_default=True, help="Maximum binding modes to output.")
@click.option("--energy_range", type=float, default=3.0, show_default=True, help="Max energy diff from best mode (kcal/mol).")
@click.option(
    "--scoring",
    type=click.Choice(list(SUPPORTED_SCORING_FUNCTIONS), case_sensitive=False),
    default="vina",
    show_default=True,
    help="Scoring function preset.",
)
@click.option("--optimizer", type=click.Choice(["bfgs", "rilc-bfgs", "lbfgs"]), default="bfgs", show_default=True)
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--score_only", is_flag=True, help="Score current ligand pose without searching.")
@click.option("--local_only", is_flag=True, help="Perform local BFGS optimization only.")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Output file (.pdbqt for single ligand, or single combined .sdf for batch).")
@click.pass_context
def main(
    ctx: click.Context,
    receptor: Path | None,
    ligand: Path | None,
    ligand_dir: Path | None,
    smiles_csv: Path | None,
    smi_col: str,
    name_col: str,
    limit: int | None,
    autobox_ligand: Path | None,
    autobox_add: float | None,
    center_x: float | None,
    center_y: float | None,
    center_z: float | None,
    size_x: float,
    size_y: float,
    size_z: float,
    exhaustiveness: int,
    num_modes: int,
    energy_range: float,
    scoring: str,
    optimizer: str,
    seed: int,
    score_only: bool,
    local_only: bool,
    out: Path | None,
) -> None:
    """vina-metal: Apple Silicon Metal-accelerated AutoDock Vina docking engine."""
    if ctx.invoked_subcommand is not None:
        return

    if receptor is None:
        click.echo(ctx.get_help())
        return

    if autobox_ligand is None:
        if (
            autobox_add is not None
            and ctx.get_parameter_source("autobox_add")
            in (ParameterSource.COMMANDLINE, ParameterSource.DEFAULT_MAP)
        ):
            raise click.UsageError("--autobox_add requires --autobox_ligand.")
        if center_x is None or center_y is None or center_z is None:
            raise click.UsageError("Specify --center_x/--center_y/--center_z or --autobox_ligand.")
        cx, cy, cz = center_x, center_y, center_z
    else:
        if autobox_add is None or not math.isfinite(autobox_add) or autobox_add < 0.0:
            raise click.BadParameter(
                f"autobox_add must be finite and >= 0.0 (got {autobox_add!r}).",
                param_hint="'--autobox_add'",
            )
        try:
            (cx, cy, cz), (ax, ay, az) = get_autobox(autobox_ligand, autobox_add=autobox_add)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="'--autobox_ligand'") from exc
        if ctx.get_parameter_source("size_x") != ParameterSource.COMMANDLINE:
            size_x = ax
        if ctx.get_parameter_source("size_y") != ParameterSource.COMMANDLINE:
            size_y = ay
        if ctx.get_parameter_source("size_z") != ParameterSource.COMMANDLINE:
            size_z = az

    t_start = time.perf_counter()
    engine = VinaMetal(sf_name=scoring, seed=seed, optimizer=optimizer)
    info = engine.device_info
    click.echo(f"vina-metal on {info.name} (Unified Memory: {info.has_unified_memory})")

    with tempfile.TemporaryDirectory() as tmpdir:
        rec_path = receptor
        if receptor.suffix.lower() != ".pdbqt":
            rec_path = Path(tmpdir) / f"{receptor.stem}.pdbqt"
            prep_receptor(receptor, rec_path)
        engine.set_receptor(rec_path)
        engine.compute_vina_maps(center=[cx, cy, cz], box_size=[size_x, size_y, size_z])
        click.echo(
            f"Affinity grids ({engine.grid_dims}) computed in {engine._last_grid_time_s * 1000:.2f} ms"
        )

        # Single-ligand mode
        if ligand is not None:
            lig_smiles: str | None = None
            lig_name = ligand.stem
            if ligand.suffix.lower() == ".sdf":
                prepped = prep_sdf_ligand(ligand)
                lig_smiles = prepped.smiles
                lig_name = prepped.name
                engine.set_ligand_from_string(prepped.pdbqt, name=prepped.name)
            else:
                engine.set_ligand_from_file(ligand)

            if score_only:
                res = engine.score()
                click.echo(f"Affinity: {res[0]:.3f} kcal/mol (inter={res[1]:.3f}, intra={res[2]:.3f})")
                return
            if local_only:
                res = engine.optimize()
                click.echo(f"Optimized affinity: {res[0]:.3f} kcal/mol (inter={res[1]:.3f}, intra={res[2]:.3f})")
                if out is not None:
                    if out.suffix.lower() == ".sdf":
                        from vina_metal.prep import pdbqt_poses_to_rdkit, stream_dock_results_sdf

                        recs = pdbqt_poses_to_rdkit(engine.poses(n_poses=1), lig_name, smiles=lig_smiles)
                        stream_dock_results_sdf(recs, out)
                    else:
                        engine.write_poses(out, n_poses=1, overwrite=True)
                return

            poses = engine.dock(exhaustiveness=exhaustiveness, n_poses=num_modes, energy_range=energy_range)
            click.echo("mode | affinity (kcal/mol) | rmsd l.b. | rmsd u.b.")
            click.echo("-----+---------------------+-----------+----------")
            for i, p in enumerate(poses, start=1):
                click.echo(f"{i:4d} | {p.affinity:19.3f} | {p.rmsd_lb:9.3f} | {p.rmsd_ub:8.3f}")
            if out is not None:
                if out.suffix.lower() == ".sdf":
                    from vina_metal.prep import pdbqt_poses_to_rdkit, stream_dock_results_sdf

                    recs = pdbqt_poses_to_rdkit(
                        engine.poses(n_poses=num_modes, energy_range=energy_range),
                        lig_name,
                        smiles=lig_smiles,
                    )
                    stream_dock_results_sdf(recs, out)
                else:
                    engine.write_poses(out, n_poses=num_modes, energy_range=energy_range, overwrite=True)
                click.echo(f"Wrote poses to {out}")
            click.echo(f"Done in {time.perf_counter() - t_start:.2f} s")
            return

        # Batch virtual screening mode (in-memory prep -> GPU dock -> single .sdf)
        batch_ligs: list[object]
        if smiles_csv is not None:
            csv_input: Path | object = smiles_csv
            if limit is not None:
                import pandas as pd

                csv_input = pd.read_csv(smiles_csv).iloc[:limit]
            batch_ligs = list(
                prep_compounds(
                    csv_input, smi_col=smi_col, name_col=name_col, seed=seed, n_jobs=-1
                )
            )
        elif ligand_dir is not None:
            batch_ligs = list(sorted(ligand_dir.glob("*.pdbqt")))
        else:
            raise click.UsageError("Provide --ligand, --ligand_dir, or --smiles_csv.")

        sdf_target = out if (out is not None and out.suffix.lower() == ".sdf") else None
        t_dock = time.perf_counter()
        results = engine.dock_batch(
            batch_ligs,  # type: ignore[arg-type]
            exhaustiveness=exhaustiveness,
            n_poses=num_modes,
            energy_range=energy_range,
            sdf_out=sdf_target,
            show_progress=True,
        )
        dock_elapsed = time.perf_counter() - t_dock
        click.echo(
            f"Docked {len(results)} ligands in {dock_elapsed:.2f} s "
            f"({len(results) / max(dock_elapsed, 1e-6):.1f} ligands/s)"
        )
        if sdf_target is not None:
            click.echo(f"Streamed all poses into single SDF: {sdf_target}")


@main.command("info")
def info_cmd() -> None:
    """Display detected Apple Metal GPU information."""
    vm = VinaMetal()
    info = vm.device_info
    click.echo(f"GPU Device:       {info.name}")
    click.echo(f"Unified Memory:   {info.has_unified_memory}")
    click.echo(f"Working Set Max:  {info.recommended_max_working_set_size / (1024**3):.2f} GiB")
    click.echo(f"Max Buffer Size:  {info.max_buffer_length / (1024**3):.2f} GiB")
    click.echo(f"Max Threads/TG:   {info.max_threads_per_threadgroup}")
    click.echo(f"Archive Hit:      {info.archive_cache_hit}")
