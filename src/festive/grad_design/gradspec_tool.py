"""
Browser tool for inspecting a folder of GRADSPEC files.

Serves a Panel app with a drop-down of every gradspec found under a folder.
Selecting one loads it, prints ``str(gs)`` (both in the browser and to the
terminal) and renders the interactive ``gs.plot()`` view beside it.

    python -m festive.grad_design.gradspec_tool --path <gradspec-folder>
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import tyro
from loguru import logger

from .gradspec import GradSpec, load_gradspec

# left-hand contents column: fixed width, scrolls to match the plot height
TEXT_W = 460
PANE_H = 780


@dataclass
class GradSpecToolConfig:
    """Options for the gradspec browser app."""

    path: str
    """Folder containing gradspec files (searched for ``pattern``)."""

    pattern: str = "*.dat"
    """Glob pattern used to find gradspecs inside ``path``."""

    recursive: bool = False
    """If True, search ``path`` recursively for ``pattern``."""

    port: int = 0
    """Port for ``pn.serve`` (0 picks a free port)."""


def find_gradspecs(
    path: Union[str, Path],
    pattern: str = "*.dat",
    recursive: bool = False,
) -> List[Path]:
    """
    List gradspec files inside a folder.

    Parameters
    ----------
    path : str or Path
        Folder to search (a single file is also accepted and returned as-is).
    pattern : str
        Glob pattern for gradspec files.
    recursive : bool
        If True, search subfolders as well.

    Returns
    -------
    list of Path
        Matching files, sorted by name.
    """
    path = Path(path).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"gradspec folder does not exist: {path}")
    files = path.rglob(pattern) if recursive else path.glob(pattern)
    return sorted((f for f in files if f.is_file()), key=lambda f: str(f))


def build_gradspec_tool(
    path: Union[str, Path],
    pattern: str = "*.dat",
    recursive: bool = False,
):
    """
    Build the Panel layout for the gradspec browser (does not serve it).

    Parameters
    ----------
    path : str or Path
        Folder containing gradspec files.
    pattern : str
        Glob pattern for gradspec files.
    recursive : bool
        If True, search ``path`` recursively.

    Returns
    -------
    panel.viewable.Viewable
        The Panel layout: a file drop-down over ``str(gs)`` (left) and
        ``gs.plot()`` (right).
    """
    import panel as pn

    pn.extension()

    root = Path(path).expanduser()
    files = find_gradspecs(root, pattern=pattern, recursive=recursive)
    if not files:
        return pn.Column(
            f"## No gradspecs found",
            f"No files matching `{pattern}` in `{root}`"
            + (" (searched recursively)" if recursive else ""),
        )

    # label -> path; labels are relative to the folder so recursive search reads nicely
    options: Dict[str, Path] = {}
    for f in files:
        try:
            label = str(f.relative_to(root))
        except ValueError:
            label = f.name
        options[label] = f

    cache: Dict[Path, GradSpec] = {}

    def _load(file: Path) -> GradSpec:
        if file not in cache:
            logger.info(f"Loading gradspec: {file}")
            cache[file] = load_gradspec(file)
        return cache[file]

    select = pn.widgets.Select(
        name="Gradspec", options=options, value=files[0], width=520
    )

    def _view(file: Path):
        try:
            gs = _load(file)
        except Exception as e:  # a bad/outdated file shouldn't kill the app
            logger.exception(f"Failed to load gradspec: {file}")
            return pn.Column(f"### Failed to load `{file}`", pn.pane.Str(repr(e)))

        # mirror the browser text in the terminal, as print(gs) would
        print(f"\n=== {file} ===")
        print(gs)

        # contents scroll independently in a fixed-width left column, so the
        # (tall, wide) plot sits beside it instead of below it
        text = pn.Column(
            pn.pane.Str(
                str(gs),
                styles={"font-size": "10pt", "line-height": "1.3"},
                sizing_mode="stretch_width",
            ),
            width=TEXT_W,
            height=PANE_H,
            scroll=True,
        )
        try:
            plot = gs.plot(show=False)
        except Exception as e:
            logger.exception(f"gs.plot() failed for {file}")
            plot = pn.Column("### `gs.plot()` failed", pn.pane.Str(repr(e)))

        return pn.Column(
            f"### `{file}`",
            pn.Row(text, pn.Spacer(width=20), plot),
        )

    return pn.Column(
        f"## Gradspec browser — `{root}`",
        select,
        pn.bind(_view, select),
    )


def serve_gradspec_tool(
    path: Union[str, Path],
    pattern: str = "*.dat",
    recursive: bool = False,
    port: int = 0,
    show: bool = True,
):
    """
    Serve the gradspec browser app (blocking) and open a browser.

    Parameters
    ----------
    path : str or Path
        Folder containing gradspec files.
    pattern : str
        Glob pattern for gradspec files.
    recursive : bool
        If True, search ``path`` recursively.
    port : int
        Port for ``pn.serve`` (0 picks a free port).
    show : bool
        If True, serve the app and open a browser. If False, just return the
        layout (useful for embedding/testing).

    Returns
    -------
    panel.viewable.Viewable
        The Panel layout.
    """
    import panel as pn

    layout = build_gradspec_tool(path, pattern=pattern, recursive=recursive)
    if show:
        pn.serve(layout, port=port, show=True)
    return layout


if __name__ == '__main__':
    args = tyro.cli(GradSpecToolConfig)
    serve_gradspec_tool(
        args.path, pattern=args.pattern, recursive=args.recursive, port=args.port
    )
