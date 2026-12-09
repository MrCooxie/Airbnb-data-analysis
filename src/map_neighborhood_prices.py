"""Frozen-prediction choropleths using actual Inside Airbnb Riga polygons.

Reproduce: python -m src.map_neighborhood_prices
Restore absent reference input: python -m src.map_neighborhood_prices --download-boundaries
No fitting, resplitting, prediction generation, basemap service, or shared writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.path import Path as PlotPath
from matplotlib.patches import PathPatch, Patch, Rectangle
import numpy as np
import pandas as pd

from src.analyze_errors import load_metadata, validate_predictions
from src.data_utils import load_split
from src.explore_data import _labels
from src.project_config import DATASET_SNAPSHOT, RESULTS_DIR, ROOT

BOUNDARY_URL = 'https://data.insideairbnb.com/latvia/riga/riga/2026-09-25/visualisations/neighbourhoods.geojson'
BOUNDARY_SHA256 = '42e970c772f444bbe5844949d1a2ef3fcafd82a5730d05200c0dabcb94d4d099'
BOUNDARY_PATH = ROOT / 'data/reference/riga_neighbourhoods.geojson'
GAP_MIN_N, PRICE_MIN_N = 10, 20
GRAY, INK = '#dce1e4', '#21373e'
TEAL, CORAL = '#087f8c', '#d96354'


def relative_gap(actual, predicted) -> np.ndarray:
    """Positive = advertised above model; denominator must be strictly positive."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Actual/predicted arrays must have matching shapes and finite values.')
    if np.any(actual <= 0) or np.any(predicted <= 0):
        raise ValueError('Actual prices and predicted denominators must be strictly positive; no epsilon repair.')
    result = 100. * (actual - predicted) / predicted
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite relative gap; no clipping or repairs are permitted.')
    return result


def project(coordinates) -> np.ndarray:
    """Local equirectangular display, lon0=24.1°, lat0=56.95°; not metric axes."""
    points = np.asarray(coordinates, dtype=float)
    return np.column_stack(((points[:, 0] - 24.1) * np.cos(np.deg2rad(56.95)), points[:, 1] - 56.95))


def signed_area(ring) -> float:
    ring = np.asarray(ring, dtype=float)
    return float(np.sum(ring[:-1, 0]*ring[1:, 1] - ring[1:, 0]*ring[:-1, 1]) / 2)


def oriented_rings(polygon) -> list[np.ndarray]:
    """Nonzero-fill paths need exterior CCW and holes CW, independent of input winding."""
    if not isinstance(polygon, (list, tuple)) or not polygon:
        raise ValueError('Polygon must have a nonempty exterior ring.')
    rings = []
    for i, raw in enumerate(polygon):
        ring = np.asarray(raw, dtype=float)
        if (ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 4
                or not np.isfinite(ring).all() or not np.array_equal(ring[0], ring[-1])
                or np.any(np.abs(ring[:, 0]) > 180) or np.any(np.abs(ring[:, 1]) > 90)):
            raise ValueError('Rings must be closed, finite lon/lat pairs with at least four positions.')
        # Translate before computing area to avoid cancellation at longitude 24°.
        area = signed_area(ring-ring[0])
        if area == 0:
            raise ValueError('Degenerate zero-area boundary ring.')
        if (area > 0) != (i == 0):
            ring = ring[::-1]
        rings.append(ring)
    return rings


def geometry_paths(geometry) -> list[PlotPath]:
    if not isinstance(geometry, dict) or geometry.get('type') not in ('Polygon', 'MultiPolygon'):
        raise ValueError('Every boundary requires non-null Polygon or MultiPolygon geometry.')
    polygons = geometry.get('coordinates')
    if geometry['type'] == 'Polygon':
        polygons = [polygons]
    if not polygons:
        raise ValueError('Empty MultiPolygon geometry.')
    paths = []
    for polygon in polygons:
        vertices, codes = [], []
        for ring in oriented_rings(polygon):
            vertices.extend(project(ring))
            codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO]*(len(ring)-2) + [PlotPath.CLOSEPOLY])
        paths.append(PlotPath(np.asarray(vertices), np.asarray(codes)))
    return paths


def load_boundaries(path: Path = BOUNDARY_PATH) -> tuple[dict, list[dict]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path.name}. Restore the committed public reference or run '
                                'python -m src.map_neighborhood_prices --download-boundaries; no fake geometry fallback.')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != BOUNDARY_SHA256:
        raise ValueError('Reference boundary SHA-256 differs from the frozen source.')
    collection = json.loads(payload)
    if collection.get('type') != 'FeatureCollection' or len(collection.get('features', [])) != 58:
        raise ValueError('Expected the complete 58-feature Riga boundary collection.')
    result, audit = {}, []
    for feature in collection['features']:
        raw = feature.get('properties', {}).get('neighbourhood')
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError('Missing boundary neighborhood name.')
        name = _labels(pd.Series([raw])).iloc[0]
        if name in result:
            raise ValueError('Boundary names collide after normalization.')
        paths = geometry_paths(feature.get('geometry'))
        result[name] = paths
        audit.append({'boundary_name_original': raw, 'neighborhood': name, 'label_repaired': raw != name})
    return dict(sorted(result.items())), audit


def aggregate(pred: pd.DataFrame, metadata: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    pred, metadata = pred.copy(), metadata.copy()
    for frame in (pred, metadata):
        frame['neighbourhood_fixed'] = _labels(frame.neighbourhood_fixed)
        unmatched = set(frame.neighbourhood_fixed) - set(names)
        if unmatched:
            raise ValueError(f'Listing neighborhoods unmatched to official boundaries: {sorted(unmatched)}')
    pred['gap_pct'] = relative_gap(pred.actual_price, pred.predicted_price)
    prices = pd.to_numeric(metadata.price_numeric, errors='coerce')
    if not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError('All companion-map prices must be finite and positive; no silent filtering.')
    metadata['price_numeric'] = prices
    test = pred.groupby('neighbourhood_fixed').gap_pct.agg(n_test='size', median_gap_pct='median')
    all_rows = metadata.groupby('neighbourhood_fixed').price_numeric.agg(n_all='size', median_actual_price='median')
    result = pd.DataFrame(index=pd.Index(sorted(names), name='neighborhood')).join(test).join(all_rows)
    for col in ('n_test', 'n_all'):
        result[col] = result[col].fillna(0).astype(int)
    result['gap_eligible'] = result.n_test.ge(GAP_MIN_N)
    result['price_eligible'] = result.n_all.ge(PRICE_MIN_N)
    return result.reset_index()


def load_inputs():
    prediction_path = RESULTS_DIR / 'predictions/rf_tuned.csv'
    metrics_path = RESULTS_DIR / 'metrics/rf_tuned.json'
    split_path = RESULTS_DIR / 'splits.csv'
    for path in (prediction_path, metrics_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing frozen prerequisite: {path}; restore it, never refit.')
    metrics = json.loads(metrics_path.read_text())
    metadata, source = load_metadata()
    pred = validate_predictions(pd.read_csv(prediction_path, dtype={'id': 'string'}),
                                load_split(split_path), metrics, metadata)
    if len(pred) != 577 or len(metadata) != 2885:
        raise ValueError('Expected frozen Riga population: exactly 577 held-out and 2885 source listings.')
    if metrics.get('dataset_snapshot') != DATASET_SNAPSHOT:
        raise ValueError('Snapshot does not match project configuration.')
    metadata = metadata.copy()
    metadata['neighbourhood_fixed'] = _labels(metadata.neighbourhood_fixed)
    return pred, metadata, [prediction_path, metrics_path, split_path, source], metrics


def _bounds(features, names):
    points = np.concatenate([path.vertices for name in names for path in features[name]])
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = (upper-lower)*.065
    return lower-margin, upper+margin


def _anchor(paths):
    # Vertex-mean anchor on largest exterior; labels are identifiers, not listing locations.
    candidates = []
    for path in paths:
        end = np.flatnonzero(path.codes == PlotPath.CLOSEPOLY)[0]+1
        ring = path.vertices[:end]
        candidates.append((abs(signed_area(ring-ring[0])), ring[:-1].mean(axis=0)))
    return max(candidates, key=lambda x: x[0])[1]


def _draw_map(ax, features, indexed, field, eligible, cmap, norm, bounds):
    for name, paths in features.items():
        row = indexed.loc[name]
        color = cmap(norm(row[field])) if row[eligible] else GRAY
        for path in paths:
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor='white', linewidth=.55,
                                   joinstyle='round', rasterized=False))
    lower, upper = bounds
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    ax.set_aspect('equal')
    ax.axis('off')
    ax.annotate('N', xy=(.96,.97), xytext=(.96,.89), xycoords='axes fraction',
                ha='center', color=INK, fontsize=9, arrowprops={'arrowstyle':'->','color':INK,'lw':1})


def render_map(table, features, output_dir: Path, kind: str):
    gap = kind == 'gap'
    flag, field, count, threshold = (('gap_eligible','median_gap_pct','n_test',GAP_MIN_N) if gap else
                                    ('price_eligible','median_actual_price','n_all',PRICE_MIN_N))
    eligible = table.loc[table[flag]].copy().sort_values('neighborhood')
    if eligible.empty:
        raise ValueError('No regions meet the declared display threshold.')
    cmap = LinearSegmentedColormap.from_list('model_gap', [TEAL,'#fcfbf7',CORAL]) if gap else \
           LinearSegmentedColormap.from_list('listed_price', ['#e1eeec','#5daaa5','#095a64'])
    if gap:
        limit = float(np.ceil(eligible[field].abs().max())) or 1.
        norm = TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    else:
        norm = Normalize(vmin=float(eligible[field].min()),vmax=float(eligible[field].max()))
    indexed = table.set_index('neighborhood')
    city_bounds = _bounds(features,list(features))
    zoom_bounds = _bounds(features,eligible.neighborhood.tolist())
    with plt.rc_context({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,
                         'svg.hashsalt':'riga-neighborhood-price-map-v1',
                         'text.color':INK,'axes.labelcolor':INK,'font.size':11}):
        fig = plt.figure(figsize=(16,9),facecolor='white')
        fig.text(.035,.945,'Listed prices vs the model' if gap else 'Advertised nightly prices',
                 fontsize=27,fontweight='bold',va='top')
        fig.text(.035,.887,'Riga neighborhoods · median listing-level gap relative to the frozen random forest'
                 if gap else 'Riga neighborhoods · median advertised price across all source listings',fontsize=14)
        fig.text(.035,.851,'Gap = 100 × (advertised − predicted) / predicted · negative: below estimate · positive: above estimate'
                 if gap else 'Descriptive prices, not model residuals · dataset price units (currency not independently verified)',
                 fontsize=10.5,color='#53676e')
        city = fig.add_axes([.025,.245,.295,.55])
        detail = fig.add_axes([.325,.245,.355,.55])
        key = fig.add_axes([.715,.255,.265,.53]); key.axis('off')
        _draw_map(city,features,indexed,field,flag,cmap,norm,city_bounds)
        _draw_map(detail,features,indexed,field,flag,cmap,norm,zoom_bounds)
        city.set_title('CITY CONTEXT · all 58 boundaries',loc='left',fontsize=11,fontweight='bold',pad=14)
        detail.set_title('DETAIL · eligible neighborhood extent',loc='left',fontsize=11,fontweight='bold',pad=14)
        lo,hi = zoom_bounds
        city.add_patch(Rectangle(lo,*(hi-lo),fill=False,edgecolor=INK,linestyle=(0,(4,3)),linewidth=.9))
        city.text(.02,.015,'Dashed box = detail extent',transform=city.transAxes,fontsize=9,color='#53676e')
        # Numbered polygon identifiers rather than overlapping full-name labels.
        for i,row in enumerate(eligible.itertuples(),1):
            x,y = _anchor(features[row.neighborhood])
            detail.text(x,y,str(i),ha='center',va='center',fontsize=9,fontweight='bold',color=INK,
                        bbox={'boxstyle':'circle,pad=.23','facecolor':'white','edgecolor':INK,'linewidth':.6},zorder=4)
        key.text(0,1.02,'NEIGHBORHOOD',fontsize=10,fontweight='bold')
        key.text(.76,1.02,'n',fontsize=10,fontweight='bold',ha='right')
        key.text(1,1.02,'GAP' if gap else 'MEDIAN',fontsize=10,fontweight='bold',ha='right')
        spacing = min(.087,.91/(len(eligible)+.2))
        for i,row in enumerate(eligible.itertuples(),1):
            y = .96-(i-1)*spacing
            value = getattr(row,field)
            key.text(.015,y,str(i),ha='center',va='center',fontsize=9,fontweight='bold',
                     bbox={'boxstyle':'circle,pad=.22','fc':'white','ec':INK,'lw':.6})
            key.text(.075,y,row.neighborhood,va='center',fontsize=10.2)
            key.text(.76,y,str(getattr(row,count)),ha='right',va='center',fontsize=10.2)
            key.text(1,y,f'{value:+.1f}%' if gap else f'{value:.2f}',ha='right',va='center',fontsize=10.2,
                     color=TEAL if gap and value<0 else CORAL if gap and value>0 else INK)
        total = int(table[count].sum()); shown = int(eligible[count].sum())
        excluded = table.loc[~table[flag]]
        absent = int(excluded[count].eq(0).sum())
        small = len(excluded)-absent
        key.text(0,-.035,f'Colored: {len(eligible)} regions · {shown:,}/{total:,} listings',fontsize=10,fontweight='bold')
        key.text(0,-.105,f'Display threshold: n ≥ {threshold} '+('held-out listings' if gap else 'source listings'),fontsize=9.5)
        cax = fig.add_axes([.35,.174,.30,.021])
        bar = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal')
        # Matplotlib rasterizes long colorbar QuadMeshes by default; keep the entire export vector.
        if bar.solids is not None:
            bar.solids.set_rasterized(False)
        if gap:
            bar.set_ticks([-limit,0,limit],labels=[f'−{limit:g}%', '0%',f'+{limit:g}%'])
        bar.ax.tick_params(labelsize=10,length=3)
        bar.set_label('Median advertised-price gap to model (%)' if gap else 'Median advertised price (dataset units)',fontsize=10,labelpad=6)
        city.legend(handles=[Patch(facecolor=GRAY,edgecolor='white',label=f'Gray: {small} regions below n={threshold}; {absent} with no listings')],
                    loc='upper left',bbox_to_anchor=(0,-.08),frameon=False,fontsize=9,handlelength=1.2)
        fig.text(.035,.075,f'Inside Airbnb Riga · snapshot {DATASET_SNAPSHOT} · '+('frozen rf_tuned holdout n=577'
                 if gap else 'all 2,885 source listings (training + test)')+
                 f' · {total-shown} listings below display threshold, retained in CSV.',fontsize=10)
        fig.text(.035,.045,'Predictive association, not objective fairness, value, or a causal neighborhood effect. Small-group estimates remain uncertain.'
                 if gap else 'Listed prices are not transactions, revenue, or evidence of neighborhood effects. Composition and small groups limit comparisons.',
                 fontsize=10,color='#53676e')
        fig.text(.035,.016,'Boundaries: Inside Airbnb · Riga 2026-09-25 neighbourhoods.geojson · local equirectangular display; no basemap · source URL / SHA-256: map_findings.md',
                 fontsize=8,color='#53676e')
        stem = 'neighborhood_price_gap' if gap else 'neighborhood_median_price'
        target = Path(output_dir)/'figures'; target.mkdir(parents=True,exist_ok=True)
        for suffix in ('svg','pdf','png'):
            kwargs = {'metadata':{'Date':None}} if suffix=='svg' else \
                     {'metadata':{'CreationDate':None,'ModDate':None}} if suffix=='pdf' else {}
            fig.savefig(target/f'{stem}.{suffix}',dpi=300,facecolor='white',**kwargs)
        plt.close(fig)


def findings(table, audit, sources, metrics):
    lines = ['# Riga neighborhood price maps','', '## Interpretation and method','',
             f'Frozen Inside Airbnb Riga snapshot **{DATASET_SNAPSHOT}**: **577 held-out listings**, '
             '**2,885 source listings**, and all **58 source boundary geometries**. No training or resplitting.',
             '`python -m src.map_neighborhood_prices` validates saved rf_tuned predictions using '
             '`src.analyze_errors.validate_predictions`: exact unique string-ID test membership, source targets and '
             'normalized metadata by ID, signed/absolute errors, and original-scale saved MAE/RMSE. '
             f'Reconciled MAE **{metrics["test_mae"]:.12f}**, RMSE **{metrics["test_rmse"]:.12f}**.',
             'The primary score is `100 * (actual_price - predicted_price) / predicted_price` per held-out listing; '
             'then the **median of those individual percentages** per normalized neighborhood. It is not a ratio '
             'of medians or a mean. Positive means advertised above the model; negative means advertised below it. '
             'Every denominator must be strictly positive and finite. No epsilon, clipping, target repair, '
             'outlier removal, new predictions, or spatial interpolation is used.',
             'This is **not objective price fairness**, transaction value, an optimal rate, or a causal location effect. '
             'Residuals can reflect omitted features, model error and listing composition. The single holdout is not '
             'a confidence interval; n≥10 does not establish significance. No host IDs, listing IDs or addresses '
             'are exported. Numbered map markers identify polygons, not listing locations.',
             'The companion map is median advertised nightly price of **all 2,885 source listings**, training and '
             'test together, with its independent **n≥20** threshold and sequential color legend. Prices use '
             '**dataset units; currency is not independently verified**. It is descriptive, not a held-out model evaluation.',
             '', '## Display inclusion and full join audit','']
    for flag,count,minimum,label in [('gap_eligible','n_test',10,'Model-relative gap'),
                                     ('price_eligible','n_all',20,'Median advertised price')]:
        selected = table.loc[table[flag]]
        excluded = table.loc[~table[flag]]
        lines.append(f'- **{label}**: {len(selected)} colored / 58 total regions; '
                     f'{int(selected[count].sum())}/{int(table[count].sum())} listings in colored regions; '
                     f'{len(excluded)} gray regions ({int(excluded[count].eq(0).sum())} with zero listings, '
                     f'{int(excluded[count].gt(0).sum())} with 1–{minimum-1}); '
                     f'{int(excluded[count].sum())} listings below threshold. No evaluation exclusion.')
    lines += ['- Boundary/listing names both use `src.explore_data._labels` (ftfy plus the two existing exact '
              'repairs). Both held-out and all-source joins have **zero unmatched labels**. Duplicate normalized '
              'boundaries, missing names, invalid/null geometries and any unmatched listing name fail explicitly.',
              f'- **{sum(row["label_repaired"] for row in audit)}/58** source boundary labels required in-memory '
              'Unicode repair. Exact raw GeoJSON bytes are retained. The CSV includes all 58 boundary rows, '
              'including count 0, missing medians as blank, eligibility flags, raw names and repaired names.',
              '- Thin white edges are genuine source polygons; holes and every MultiPolygon component are retained. '
              'Ring orientation is normalized in memory solely for correct vector nonzero-fill holes. No guessed '
              'grid, point cloud, or external raster basemap is used.',
              '- Coordinates are longitude/latitude from GeoJSON. Projection is a local equirectangular display: '
              '`x = (lon - 24.1) * cos(56.95 degrees)`, `y = lat - 56.95`. Equal axis scale; no metric distance '
              'claim or scale bar. City context shows all 58 regions; the dashed box is the detail extent. '
              'Detail bounds enclose every eligible region, not only the central core.',
              '- Primary colors are symmetric about exactly zero; the limit is the ceiling of the largest '
              'eligible absolute median (no clipping). Teal = below model, coral = above model. Companion '
              'colors span the full eligible median-price range. Gray means below the map-specific count '
              'threshold or no listings, not a zero price/gap. All observations contribute to CSV summaries; '
              'extremes are retained, and listing-level records are not publicly exported.',
              '', '## Eligible model-relative results','',
              '| Neighborhood | Held-out n | Median gap (%) |','|---|---:|---:|']
    for row in table.loc[table.gap_eligible].itertuples():
        lines.append(f'| {row.neighborhood} | {row.n_test} | {row.median_gap_pct:+.6f} |')
    lines += ['', '## Eligible all-source median-price results','',
              '| Neighborhood | Source n | Median advertised price (dataset units) |','|---|---:|---:|']
    for row in table.loc[table.price_eligible].itertuples():
        lines.append(f'| {row.neighborhood} | {row.n_all} | {row.median_actual_price:.6f} |')
    lines += ['', '## Source and reproducibility','',f'Boundary source: **Inside Airbnb**, matching Riga '
              f'2026-09-25 snapshot. URL: {BOUNDARY_URL}',
              f'Frozen boundary SHA-256: `{BOUNDARY_SHA256}` (104,160 bytes; 58 features). '
              'Public boundary data saved without modification at `data/reference/riga_neighbourhoods.geojson`; '
              'source metadata at `data/reference/riga_neighbourhoods.source.json`.',
              'If reference data is missing, run `python -m src.map_neighborhood_prices --download-boundaries`. '
              'Download requires the exact recorded SHA-256; it will never overwrite a mismatching existing reference. '
              'Ordinary reproduction is offline. No new dependencies are required beyond existing project plotting/data libraries.',
              'Outputs: `results/neighborhood_price_map.csv`, this report, and '
              '`results/figures/neighborhood_price_gap.{svg,pdf,png}` plus '
              '`results/figures/neighborhood_median_price.{svg,pdf,png}`. SVG and PDF contain vector polygons '
              'and text (no raster layers); PNG is 300 DPI. These map-only outputs are the only files regenerated.',
              '', '### Input and implementation SHA-256','', '| Path | SHA-256 |','|---|---|']
    for path in sources:
        lines.append(f'| `{path.relative_to(ROOT)}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}` |')
    return '\n'.join(lines)+'\n'


def download_boundaries():
    if BOUNDARY_PATH.exists():
        load_boundaries()  # Never silently replace modified input.
        return
    payload = urllib.request.urlopen(BOUNDARY_URL,timeout=60).read()
    if hashlib.sha256(payload).hexdigest() != BOUNDARY_SHA256:
        raise ValueError('Downloaded boundary content differs from frozen source; nothing written.')
    BOUNDARY_PATH.parent.mkdir(parents=True,exist_ok=True)
    BOUNDARY_PATH.write_bytes(payload)
    BOUNDARY_PATH.with_suffix('.source.json').write_text(json.dumps({
        'source':'Inside Airbnb, Riga snapshot 2026-09-25','url':BOUNDARY_URL,
        'sha256':BOUNDARY_SHA256,'bytes':len(payload),'features':58,
        'coordinate_order':'longitude, latitude (GeoJSON)',
        'label_normalization':'src.explore_data._labels; raw GeoJSON bytes preserved'},indent=2)+'\n')


def run_pipeline(output_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    pred, metadata, sources, metrics = load_inputs()
    features, audit = load_boundaries()
    source_paths = sources + [BOUNDARY_PATH, BOUNDARY_PATH.with_suffix('.source.json')]
    source_paths += [ROOT/'src'/name for name in ('map_neighborhood_prices.py','analyze_errors.py',
                     'data_utils.py','explore_data.py','prepare_data.py','project_config.py')]
    before = {path:hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    table = aggregate(pred,metadata,list(features))
    table = table.merge(pd.DataFrame(audit),on='neighborhood',validate='one_to_one')
    if len(table) != 58 or table.n_test.sum() != 577 or table.n_all.sum() != 2885:
        raise ValueError('Aggregation lost input regions or observations.')
    output_dir = Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    for kind in ('gap','price'):
        render_map(table,features,output_dir,kind)
    table.to_csv(output_dir/'neighborhood_price_map.csv',index=False,float_format='%.15g')
    (output_dir/'map_findings.md').write_text(findings(table,audit,source_paths,metrics),encoding='utf-8')
    if before != {path:hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}:
        raise RuntimeError('A protected input changed during map generation.')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-boundaries',action='store_true',help='Restore absent pinned public GeoJSON; verify SHA-256.')
    parser.add_argument('--output-dir',type=Path,default=RESULTS_DIR,help='Map-only output directory.')
    args = parser.parse_args()
    if args.download_boundaries:
        download_boundaries()
    table = run_pipeline(args.output_dir)
    print(f'Mapped all {len(table)} boundaries: gap {int(table.gap_eligible.sum())} eligible '
          f'({int(table.loc[table.gap_eligible,"n_test"].sum())}/577 holdout); '
          f'median price {int(table.price_eligible.sum())} eligible '
          f'({int(table.loc[table.price_eligible,"n_all"].sum())}/2885 source). '
          'Wrote map-only CSV, findings, and six vector/300-DPI figure exports.')


if __name__ == '__main__':
    main()
