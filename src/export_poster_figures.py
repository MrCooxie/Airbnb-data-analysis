"""Export existing poster renderers as editable SVG and vector PDF, without fits.

Reproduce: ``python -m src.export_poster_figures`` (project dependencies only).
Reads saved feature/ablation/error tables and validated saved RF predictions;
EDA uses the read-only load_eda_data API. No analysis pipeline or estimator is
run. Existing renderers, captions, chart values and PNGs remain unchanged.
Model comparison and maps are deliberately outside this module's scope.

The native renderers close their figures and do not return them. A scoped
Figure.savefig interception saves their PNGs only in a scratch temporary
directory, and exports the SAME live figures to SVG/PDF before closure. This
patch is process-global: invoke this command in its own process, not concurrently
with other plotting threads. Only the 18 named vector targets are published.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import pandas as pd

from src import analyze_errors as errors
from src import explore_data as eda
from src import feature_analysis as features
from src.data_utils import load_split
from src.project_config import RESULTS_DIR

FIGURE_NAMES = (
    "feature_importance", "location_impact", "amenity_impact",
    "actual_vs_predicted", "error_by_neighborhood", "error_by_price_range",
    "error_by_room_type", "price_distribution", "neighborhood_prices",
)
FORMATS = ("svg", "pdf")
SVG_NS = "{http://www.w3.org/2000/svg}"


def verify_vector(path: Path) -> dict[str, int]:
    """Reject rasterized exports or text converted to outlines."""
    if path.suffix == ".svg":
        root = ET.parse(path).getroot()
        counts = {name: len(root.findall(f".//{SVG_NS}{name}"))
                  for name in ("path", "text", "image")}
        if counts["image"] or not counts["path"] or not counts["text"]:
            raise ValueError(f"Expected vector paths/editable text and no images: {path}")
        if "data:image" in path.read_text(encoding="utf-8"):
            raise ValueError(f"Embedded raster data in {path}")
        return counts
    content = path.read_bytes()
    if (not content.startswith(b"%PDF-") or b"/Subtype /Image" in content
            or b"/FontFile2" not in content):
        raise ValueError(f"Expected vector PDF with embedded TrueType fonts: {path}")
    return {"images": 0, "embedded_truetype": content.count(b"/FontFile2")}


@contextmanager
def _vector_saves(directory: Path):
    """Redirect native saves to scratch; strip PNG-only metadata for vectors."""
    savefig = Figure.savefig
    captured: set[str] = set()

    def save(figure, filename, *args, **kwargs):
        path = Path(filename)
        if path.stem not in FIGURE_NAMES or path.suffix != ".png":
            raise ValueError(f"Unexpected renderer save target: {filename}")
        if path.stem in captured:
            raise ValueError(f"Duplicate renderer save target: {filename}")
        captured.add(path.stem)
        # Never pass the native save path to the real savefig implementation.
        savefig(figure, directory / path.name, *args, **kwargs)
        vector_options = {k: v for k, v in kwargs.items() if k not in ("metadata", "format")}
        for suffix in FORMATS:
            metadata = ({"Date": None} if suffix == "svg" else
                        {"CreationDate": None, "ModDate": None})
            savefig(figure, directory / f"{path.stem}.{suffix}", *args,
                    format=suffix, metadata=metadata, **vector_options)

    settings = {"svg.fonttype": "none", "svg.hashsalt": "airbnb-poster-v1",
                "pdf.fonttype": 42, "pdf.use14corefonts": False,
                "text.usetex": False}
    with matplotlib.rc_context(settings), patch.object(Figure, "savefig", save):
        yield captured


def export_figures(output_dir: Path = RESULTS_DIR / "figures") -> list[Path]:
    """Render from read-only prerequisites; publish only after all checks pass."""
    # Resolve prerequisites before starting any output. Missing saved evidence
    # raises directly; there is deliberately no fallback to training/analysis.
    selected = features.load_selected()
    importance = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    ablation = pd.read_csv(RESULTS_DIR / "feature_ablation.csv")
    folds = pd.read_csv(RESULTS_DIR / "feature_ablation_folds.csv")
    summary = pd.read_csv(RESULTS_DIR / "error_analysis.csv")
    if summary.plot_eligible.dtype != bool:
        raise ValueError("Saved error_analysis.csv plot_eligible must be boolean")
    predictions = pd.read_csv(RESULTS_DIR / "predictions/rf_tuned.csv", dtype={"id": "string"})
    metrics = json.loads((RESULTS_DIR / "metrics/rf_tuned.json").read_text(encoding="utf-8"))
    metadata, _ = errors.load_metadata()
    frame = errors.validate_predictions(predictions, load_split(), metrics, metadata)
    model, _ = eda.load_eda_data()
    n_training = selected["n_train"]
    if set(ablation.n_training) != {n_training}:
        raise ValueError("Saved ablation training count disagrees with selected metrics")
    overall = summary.loc[summary.section.eq("overall")]
    if len(overall) != 1 or overall.n.iloc[0] != len(frame):
        raise ValueError("Saved error summary count disagrees with validated predictions")
    # Validation only: no refits, new predictions or persisted metric changes.
    features.verify_reference(ablation, folds, selected)
    output_dir = Path(output_dir)
    # TMPDIR is honored; otherwise use Hermes scratch, never the system temp dir.
    scratch = Path(os.environ.get("TMPDIR", str(Path.home() / ".hermes/cache/scratch")))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="airbnb-poster-", dir=scratch) as temporary:
        staging = Path(temporary)
        try:
            with _vector_saves(staging) as captured:
                features.plot_importance(importance, staging / "feature_importance.png")
                for removed, name in (("without_coordinates", "location_impact"),
                                      ("without_amenities", "amenity_impact")):
                    features.plot_ablation(ablation, folds, removed, staging / f"{name}.png", n_training)
                errors.plot_actual(frame, staging / "actual_vs_predicted.png")
                for section, name in (("neighborhood", "error_by_neighborhood"),
                                      ("price_band", "error_by_price_range"),
                                      ("room_type", "error_by_room_type")):
                    errors.plot_groups(summary, section, staging / f"{name}.png", len(frame))
                eda.plot_price_distribution(model, staging / "price_distribution.png")
                eda.plot_neighborhood_prices(model, staging / "neighborhood_prices.png")
            if captured != set(FIGURE_NAMES):
                raise ValueError(f"Incomplete export: {sorted(captured)}")
            names = [f"{name}.{suffix}" for name in FIGURE_NAMES for suffix in FORMATS]
            for name in names:
                verify_vector(staging / name)
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in names:
                shutil.copyfile(staging / name, output_dir / name)
        finally:
            plt.close("all")
    return [output_dir / name for name in names]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    paths = export_figures(args.output_dir)
    for path in paths:
        print(path)
    print(f"Verified {len(paths)} vector exports ({len(FIGURE_NAMES)} SVG/PDF pairs); no fits or PNG changes.")


if __name__ == "__main__":
    main()
