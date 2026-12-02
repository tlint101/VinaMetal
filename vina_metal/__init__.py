"""vina-metal: Apple Silicon Metal-accelerated AutoDock Vina molecular docking engine."""

from pathlib import Path

__version__ = "0.1.1"


def default_shader_dir() -> Path:
    """Return the path to bundled Metal (.metal) shader sources."""
    pkg_shaders = Path(__file__).resolve().parent / "shaders"
    if pkg_shaders.is_dir():
        return pkg_shaders
    repo_shaders = Path(__file__).resolve().parents[1] / "shaders"
    if repo_shaders.is_dir():
        return repo_shaders
    raise FileNotFoundError("Could not locate vina-metal Metal shader directory.")


from vina_metal.dock import BatchDockResult, VinaMetal  # noqa: E402

__all__ = ["VinaMetal", "BatchDockResult", "default_shader_dir", "__version__"]
