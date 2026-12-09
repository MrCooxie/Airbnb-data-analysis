"""Clean poster-only copies; original renderers, data, and analytical exports stay intact.

Reproduce: python -m src.export_clean_poster_figures
All scientific footnotes removed from the artwork are retained verbatim in
FIGURE_NOTES.md. Add the source once in the final Canva poster footer, and use
these notes for the relevant methodological qualifications. No fit or prediction
is run. Invoke in a dedicated process (the scoped savefig hook is process-global).
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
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
from matplotlib.text import Text
import pandas as pd

from src import export_poster_figures as original
from src import evaluate_models as evaluation
from src import map_neighborhood_prices as maps
from src.project_config import RESULTS_DIR, ROOT

FIGURE_NAMES = ("model_comparison",) + original.FIGURE_NAMES + (
    "neighborhood_median_price", "neighborhood_price_gap")
FORMATS = ("svg", "pdf", "png")
DEFAULT_OUTPUT = RESULTS_DIR / "figures/poster"


def _hashes(output_dir: Path) -> dict[str, str]:
    """Protect existing analysis artifacts and source/input files, not caches."""
    result = {}
    for directory in (ROOT / "src", ROOT / "data", RESULTS_DIR):
        for path in directory.rglob("*"):
            if (not path.is_file() or "__pycache__" in path.parts
                    or output_dir == path or output_dir in path.parents):
                continue
            result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _text_inventory(figure) -> Counter:
    return Counter(text.get_text() for text in figure.findobj(Text)
                   if text.get_visible() and text.get_text())


@contextmanager
def _clean_saves(staging: Path, raw: Path):
    """Capture the same live artists; hide only low figure-level footnotes.

    Native SVG/PDF/PNG saves stay in disposable scratch. Repeated saves from
    the model-comparison/map renderers emit only one clean set per chart.
    """
    savefig = Figure.savefig
    captured = {}

    def save(figure, filename, *args, **kwargs):
        path = Path(filename).resolve()
        if raw.resolve() not in path.parents or path.stem not in FIGURE_NAMES:
            raise ValueError(f"Refusing non-scratch renderer output: {filename}")
        # Honor native saves ONLY inside our disposable scratch directory.
        savefig(figure, filename, *args, **kwargs)
        if path.stem in captured:
            return
        figure.canvas.draw()
        footers = [text for text in figure.texts
                   if text.get_visible() and text.get_position()[1] < .12]
        # The upstream importance renderer already has no figure-level footer.
        if not footers and path.stem != "feature_importance":
            raise ValueError(f"No declared footer found for {path.stem}")
        removed = [text.get_text() for text in footers]
        before = _text_inventory(figure)
        original_size = list(figure.get_size_inches())
        options = {k: v for k, v in kwargs.items()
                   if k not in ("metadata", "format", "bbox_inches", "pad_inches", "dpi", "facecolor")}
        try:
            for text in footers:
                text.set_visible(False)
            expected = before - Counter(removed)
            if _text_inventory(figure) != expected:
                raise RuntimeError("Unexpected text change during footer removal")
            bbox = figure.get_tightbbox(figure.canvas.get_renderer())
            with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42,
                                        "pdf.use14corefonts": False, "text.usetex": False,
                                        "svg.hashsalt": "riga-clean-poster-v1"}):
                for suffix in FORMATS:
                    metadata = ({"Date": None} if suffix == "svg" else
                                {"CreationDate": None, "ModDate": None} if suffix == "pdf" else
                                {"Software": "src.export_clean_poster_figures"})
                    savefig(figure, staging / f"{path.stem}_poster.{suffix}",
                            format=suffix, dpi=300, facecolor="white", bbox_inches="tight",
                            pad_inches=.06, metadata=metadata, **options)
            if _text_inventory(figure) != expected:
                raise RuntimeError("Saving changed essential chart text")
            captured[path.stem] = {"removed_footnotes": removed,
                                   "original_inches": original_size,
                                   "tight_inches": [bbox.width + .12, bbox.height + .12],
                                   "retained_text_artists": sum(expected.values())}
        finally:
            for text in footers:
                text.set_visible(True)
        if _text_inventory(figure) != before:
            raise RuntimeError("Original figure text was not restored")

    with patch.object(Figure, "savefig", save):
        yield captured


def _notes(captured: dict) -> str:
    lines = ["# Clean poster figure notes", "",
             "Reproduce: `python -m src.export_clean_poster_figures`", "",
             "These are poster-only copies of the original live renderers. Only figure-level text "
             "below y=0.12 is hidden; axes, labels, legends, thresholds, headers, values, error bars, "
             "map geometry and color limits are unchanged. Tight bounding boxes trim outside whitespace "
             "without stretching the drawing. PNGs are 300 DPI; SVG text is editable and PDFs embed TrueType fonts.", "",
             "## Final poster attribution and caveats", "",
             "Place the Inside Airbnb Riga source/snapshot attribution once in the final Canva poster footer. "
             "Do not discard the scientific qualifications below when writing the poster captions. "
             "Model-relative gaps are not objective fairness or causal effects; the all-source median-price "
             "map is descriptive and is not a held-out evaluation. Prices use dataset units; currency is unverified.", "",
             "No estimator fitting, prediction generation, pipeline execution, or analytical output replacement occurs.", ""]
    for name in FIGURE_NAMES:
        record = captured[name]
        lines += [f"## {name}_poster", "", "Removed from artwork (verbatim):", ""]
        if not record["removed_footnotes"]:
            lines += ["None; the source renderer already has no figure-level footer.", ""]
        if name == "feature_importance":
            lines += ["Scientific context: frozen tuned RF; training-only five-fold permutation "
                      "importance with ten repeats per fold. Whiskers show pooled population SD, "
                      "not confidence intervals. Importance measures predictive dependence, not causation. "
                      "See `results/feature_findings.md` for source and protocol details.", ""]
        for text in record["removed_footnotes"]:
            lines += ["> " + line for line in text.splitlines()] + [""]
        lines += [f"Preserved visible text artists: {record['retained_text_artists']}. "
                  f"Original canvas (inches): {record['original_inches']}; "
                  f"tight canvas including 0.06-inch margins: {record['tight_inches']}.", ""]
    return "\n".join(lines) + "\n"


def _render_nine(raw: Path) -> None:
    """Use the existing read-only loaders, validators and nine chart renderers."""
    features, errors, eda = original.features, original.errors, original.eda
    selected = features.load_selected()
    importance = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    ablation = pd.read_csv(RESULTS_DIR / "feature_ablation.csv")
    folds = pd.read_csv(RESULTS_DIR / "feature_ablation_folds.csv")
    summary = pd.read_csv(RESULTS_DIR / "error_analysis.csv")
    if summary.plot_eligible.dtype != bool:
        raise ValueError("Saved error summary eligibility must be boolean")
    predictions = pd.read_csv(RESULTS_DIR / "predictions/rf_tuned.csv", dtype={"id": "string"})
    metrics = json.loads((RESULTS_DIR / "metrics/rf_tuned.json").read_text())
    metadata, _ = errors.load_metadata()
    frame = errors.validate_predictions(predictions, original.load_split(), metrics, metadata)
    model, _ = eda.load_eda_data()
    n = selected["n_train"]
    overall = summary.loc[summary.section.eq("overall")]
    if set(ablation.n_training) != {n} or len(overall) != 1 or overall.n.iloc[0] != len(frame):
        raise ValueError("Saved training/held-out counts disagree")
    features.verify_reference(ablation, folds, selected)
    features.plot_importance(importance, raw / "feature_importance.png")
    for removed, name in (("without_coordinates", "location_impact"),
                          ("without_amenities", "amenity_impact")):
        features.plot_ablation(ablation, folds, removed, raw / f"{name}.png", n)
    errors.plot_actual(frame, raw / "actual_vs_predicted.png")
    for section, name in (("neighborhood", "error_by_neighborhood"),
                          ("price_band", "error_by_price_range"),
                          ("room_type", "error_by_room_type")):
        errors.plot_groups(summary, section, raw / f"{name}.png", len(frame))
    eda.plot_price_distribution(model, raw / "price_distribution.png")
    eda.plot_neighborhood_prices(model, raw / "neighborhood_prices.png")


def export_figures(output_dir: Path = DEFAULT_OUTPUT) -> list[Path]:
    output_dir = Path(output_dir).resolve()
    if output_dir == (RESULTS_DIR / "figures").resolve():
        raise ValueError("Use a separate poster-only directory, not the analytical figure directory")
    protected = _hashes(output_dir)
    scratch = Path(os.environ.get("TMPDIR", str(Path.home() / ".hermes/cache/scratch")))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="airbnb-clean-poster-", dir=scratch) as temporary:
        staging = Path(temporary)
        raw = staging / "raw"
        raw.mkdir()
        try:
            with _clean_saves(staging, raw) as captured:
                _render_nine(raw)
                evaluation._plot_poster_comparison(pd.read_csv(RESULTS_DIR / "model_comparison.csv"),
                                                   raw / "model_comparison.png")
                # Validate pinned inputs and reuse the saved aggregate; never recompute predictions.
                maps.load_inputs()
                boundaries, _ = maps.load_boundaries()
                table = pd.read_csv(RESULTS_DIR / "neighborhood_price_map.csv")
                if (len(table) != 58 or set(table.neighborhood) != set(boundaries)
                        or table.n_test.sum() != 577 or table.n_all.sum() != 2885
                        or table.gap_eligible.dtype != bool or table.price_eligible.dtype != bool):
                    raise ValueError("Saved map table fails frozen population/eligibility checks")
                for kind in ("price", "gap"):
                    maps.render_map(table, boundaries, raw, kind)
            if set(captured) != set(FIGURE_NAMES):
                raise ValueError(f"Incomplete poster export: {sorted(captured)}")
            names = [f"{stem}_poster.{suffix}" for stem in FIGURE_NAMES for suffix in FORMATS]
            for name in names:
                path = staging / name
                if path.suffix in (".svg", ".pdf"):
                    original.verify_vector(path)
                else:
                    from PIL import Image
                    with Image.open(path) as image:
                        image.verify()
                if path.suffix == ".svg":
                    root = ET.parse(path).getroot()
                    text = " ".join(root.itertext())
                    if "Inside Airbnb" in text:
                        raise ValueError(f"Provenance footer remains: {name}")
            (staging / "FIGURE_NOTES.md").write_text(_notes(captured), encoding="utf-8")
            (staging / "export_manifest.json").write_text(
                json.dumps(captured, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if _hashes(output_dir) != protected:
                raise RuntimeError("A protected source, data or analytical result changed")
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in names + ["FIGURE_NOTES.md", "export_manifest.json"]:
                shutil.copyfile(staging / name, output_dir / name)
        finally:
            plt.close("all")
    return [output_dir / name for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    paths = export_figures(args.output_dir)
    print(f"Verified {len(paths)} clean exports: {len(FIGURE_NAMES)} SVG/PDF/300-DPI PNG sets.")
    print(f"Output: {Path(args.output_dir).resolve()}")
    print("Notes: FIGURE_NOTES.md; original analysis, data and figures unchanged.")


if __name__ == "__main__":
    main()
