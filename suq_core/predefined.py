# -*- coding: utf-8 -*-
"""
Predefined slope units: polygons given by the user (water bodies, plains, dams, road cuts and
fills, terraces, ...) that are laid over the slope units and kept exactly as they are.

Flow and half-basins are calculated on the whole DEM, but the predefined cells do not count in
the statistics that divide the half-basins (``create_slope_units(predefined_mask=...)``). The
predefined polygons are overlaid: the cells they touch take a code of their own (-1001, -1002, ...), and every slope
unit they cut is exploded into its contiguous pieces, each one a new slope unit. Pieces that
end up too small are left to the cleaning, which never merges across a predefined unit.

On the raster a predefined unit occupies every cell it touches, so that even a polygon
narrower than a cell (a road) separates the units on its two sides. On the vector the
predefined polygons keep their exact borders: the partly covered cells around them are cut
along the polygon and given to the slope unit next to them.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal, ogr, osr
from scipy import ndimage

from .slope_units import clump_labels

# labels of the predefined units: -1001, -1002, ...
PREDEFINED_BASE = -1000
PREDEFINED_NAME = "Predefined unit"


def is_predefined(labels):
    """True where the label is the code of a predefined unit."""
    return labels < PREDEFINED_BASE


@dataclass
class PredefinedUnit:
    """One predefined polygon (single part)."""

    code: int                          # label in rasters and su_id in vectors (<= -1001)
    geometry: ogr.Geometry             # 2D polygon in the CRS of the DEM
    source_id: int = 0                 # feature of the input layer it comes from
    attributes: Dict[str, object] = field(default_factory=dict)


@dataclass
class PredefinedSet:
    """The predefined units of a run, rasterized on the grid of the DEM."""

    units: List[PredefinedUnit]
    raster: np.ndarray                 # codes on every touched cell, 0 elsewhere
    n_outside: int = 0                 # polygons that do not touch the DEM (left out)
    n_overlaps: int = 0                # polygons cut because they overlap a previous one
    n_strips: int = 0                  # strips without cells in the last vector written

    @property
    def mask(self) -> np.ndarray:
        return self.raster != 0


# ------------------------------------------------------------------------- geometry helpers
def polygon_parts(geom: Optional[ogr.Geometry], min_area: float = 0.0) -> List[ogr.Geometry]:
    """Single polygons (larger than ``min_area``) of any geometry."""
    if geom is None or geom.IsEmpty():
        return []
    kind = ogr.GT_Flatten(geom.GetGeometryType())
    if kind == ogr.wkbPolygon:
        return [geom.Clone()] if geom.GetArea() > min_area else []
    out: List[ogr.Geometry] = []
    if kind in (ogr.wkbMultiPolygon, ogr.wkbGeometryCollection):
        for i in range(geom.GetGeometryCount()):
            out.extend(polygon_parts(geom.GetGeometryRef(i), min_area))
    return out


def clean_polygon(geom: Optional[ogr.Geometry]) -> Optional[ogr.Geometry]:
    """Valid 2D copy of a polygon or multipolygon, without curves; None if nothing is left."""
    if geom is None or geom.IsEmpty():
        return None
    g = geom.GetLinearGeometry() if geom.HasCurveGeometry() else geom.Clone()
    g.FlattenTo2D()
    if not g.IsValid():
        g = g.MakeValid()
    parts = polygon_parts(g)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else as_multipolygon(parts)


def polygon_area(geom: Optional[ogr.Geometry]) -> float:
    """Area of the polygons of any geometry (OGR also gives an area to closed lines)."""
    return sum(p.GetArea() for p in polygon_parts(geom))


def as_multipolygon(parts: Sequence[ogr.Geometry]) -> ogr.Geometry:
    multi = ogr.Geometry(ogr.wkbMultiPolygon)
    for p in parts:
        multi.AddGeometry(p)
    return multi


def union_all(parts: Sequence[ogr.Geometry]) -> ogr.Geometry:
    """Union of polygons."""
    if len(parts) == 1:
        return parts[0].Clone()
    return as_multipolygon(parts).UnionCascaded()


def memory_vector(name: str):
    """In-memory vector dataset (the OGR driver was renamed in GDAL 3.11)."""
    new = int(gdal.VersionInfo("VERSION_NUM")) >= 3110000
    return ogr.GetDriverByName("MEM" if new else "Memory").CreateDataSource(name)


class _EnvelopeIndex:
    """Envelopes of a list of geometries, to find quickly those near another one."""

    def __init__(self, geoms: Sequence[ogr.Geometry]):
        env = np.array([g.GetEnvelope() for g in geoms], dtype=np.float64).reshape(-1, 4)
        self.env = env

    def near(self, geom: ogr.Geometry, tol: float = 0.0) -> List[int]:
        if self.env.shape[0] == 0:
            return []
        x0, x1, y0, y1 = geom.GetEnvelope()
        e = self.env
        hit = (e[:, 0] <= x1 + tol) & (e[:, 1] >= x0 - tol) & (e[:, 2] <= y1 + tol) & (e[:, 3] >= y0 - tol)
        return np.flatnonzero(hit).tolist()


# --------------------------------------------------------------------- building and overlay
def build_predefined(
    features: Sequence[Tuple[int, ogr.Geometry, Dict[str, object]]],
    reference,
    valid_mask: np.ndarray,
) -> PredefinedSet:
    """
    Predefined units from ``(feature id, geometry, attributes)``, in the CRS of ``reference``.

    Multipart polygons are exploded. Where polygons overlap, the first one keeps the overlap.
    Polygons that do not touch any valid cell are left out.
    """
    tiny = 1e-6 * reference.cell_area
    singles: List[Tuple[int, ogr.Geometry, Dict[str, object]]] = []
    for fid, geom, attrs in features:
        for part in polygon_parts(clean_polygon(geom), tiny):
            singles.append((int(fid), part, attrs))

    n_overlaps = 0
    kept: List[Tuple[int, ogr.Geometry, Dict[str, object]]] = []
    index = _EnvelopeIndex([s[1] for s in singles])
    for i, (fid, geom, attrs) in enumerate(singles):
        below = [singles[j][1] for j in index.near(geom) if j < i and singles[j][1].Intersects(geom)]
        rest = geom
        for other in below:
            if rest is None or not rest.Intersects(other):
                continue
            if polygon_area(rest.Intersection(other)) > tiny:
                rest = clean_polygon(rest.Difference(other))
        if rest is not geom:
            n_overlaps += 1
        for part in polygon_parts(rest, tiny):
            kept.append((fid, part, attrs))

    codes = _rasterize_touched([k[1] for k in kept], reference)
    codes[~valid_mask] = 0
    present = np.zeros(len(kept) + 1, dtype=bool)
    present[np.unique(codes)] = True
    # a polygon may touch only cells taken by others: it is inside the DEM all the same
    units: List[PredefinedUnit] = []
    new_code = np.zeros(len(kept) + 1, dtype=np.int32)
    n_outside = 0
    for i, (fid, geom, attrs) in enumerate(kept, start=1):
        if not present[i] and not _touches_valid(geom, reference, valid_mask):
            n_outside += 1
            continue
        code = PREDEFINED_BASE - (len(units) + 1)
        new_code[i] = code
        units.append(PredefinedUnit(code, geom, fid, attrs))
    return PredefinedSet(units, new_code[codes], n_outside, n_overlaps)


def _rasterize_touched(geoms: Sequence[ogr.Geometry], reference) -> np.ndarray:
    """
    1-based index of the geometry on every cell it touches (0 = none). Where two of them
    touch a cell, the one covering its centre has priority.
    """
    rows, cols = reference.shape
    ds = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Int32)
    ds.SetGeoTransform(reference.geotransform)
    if reference.projection:
        ds.SetProjection(reference.projection)
    if geoms:
        srs = None
        if reference.projection:
            srs = osr.SpatialReference()
            srs.ImportFromWkt(reference.projection)
        vds = memory_vector("p")
        layer = vds.CreateLayer("p", srs=srs, geom_type=ogr.wkbPolygon)
        layer.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
        for i, g in enumerate(geoms, start=1):
            f = ogr.Feature(layer.GetLayerDefn())
            f.SetField("v", i)
            f.SetGeometry(g)
            layer.CreateFeature(f)
        gdal.RasterizeLayer(ds, [1], layer, options=["ATTRIBUTE=v", "ALL_TOUCHED=TRUE"])
        gdal.RasterizeLayer(ds, [1], layer, options=["ATTRIBUTE=v"])
    return ds.GetRasterBand(1).ReadAsArray().astype(np.int32)


def _touches_valid(geom: ogr.Geometry, reference, valid_mask: np.ndarray) -> bool:
    return bool(np.any((_rasterize_touched([geom], reference) > 0) & valid_mask))


def overlay_predefined(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Take the predefined cells out of the slope units and explode the units they cut: every
    contiguous piece becomes a unit of its own. Cells with no unit (<= 0) are set to 0.
    """
    free = (labels > 0) & ~mask
    out, _ = clump_labels(np.where(free, labels, 0), free)
    return out


def stamp_predefined(labels: np.ndarray, predefined: Optional[PredefinedSet]) -> np.ndarray:
    """Write the codes of the predefined units into the final labels."""
    if predefined is None:
        return labels
    return np.where(predefined.mask, predefined.raster, labels).astype(np.int32)


# ------------------------------------------------------------------------------ exact vector
def exact_polygons(
    labels: np.ndarray,
    reference,
    predefined: PredefinedSet,
) -> Tuple[List[Tuple[int, ogr.Geometry]], int]:
    """
    Polygons of the (stamped) labels with the exact borders of the predefined units.

    Returns ``[(label, polygon)]`` without the predefined units themselves, and the number of
    strips narrower than a cell, enclosed by predefined units, that became units of their
    own (numbered after the largest label; they have no cells on the raster).
    """
    pre = is_predefined(labels)
    free = (labels != 0) & ~pre
    patches, n_patches = clump_labels(labels.astype(np.int64), free)
    patch_label = np.zeros(n_patches + 1, dtype=np.int64)
    patch_label[patches[free]] = labels[free]

    # the touched cells are given to the nearest patch, then cut along the polygons
    grown = patches
    if n_patches and np.any(pre):
        idx = ndimage.distance_transform_edt(patches == 0, return_distances=False, return_indices=True)
        grown = np.where(pre, patches[idx[0], idx[1]], patches)
    touched = np.zeros(n_patches + 1, dtype=bool)
    touched[np.unique(grown[pre])] = True

    # a cell of every patch; its centre tells which part of a cut polygon holds the patch
    flat = patches.ravel()
    ids, first = np.unique(flat, return_index=True)
    gt = reference.geotransform
    centre = {}
    for pid, pos in zip(ids.tolist(), first.tolist()):
        r, c = divmod(pos, labels.shape[1])
        centre[pid] = (
            gt[0] + (c + 0.5) * gt[1] + (r + 0.5) * gt[2],
            gt[3] + (c + 0.5) * gt[4] + (r + 0.5) * gt[5],
        )

    tiny = 1e-6 * reference.cell_area
    index = _EnvelopeIndex([u.geometry for u in predefined.units])
    out: List[Tuple[int, ogr.Geometry]] = []
    mains: Dict[int, ogr.Geometry] = {}
    fragments: List[ogr.Geometry] = []
    for pid, geom in _polygonize(grown, reference):
        if not touched[pid]:
            out.append((int(patch_label[pid]), geom))
            continue
        near = [predefined.units[i].geometry for i in index.near(geom)]
        rest = clean_polygon(geom.Difference(union_all(near))) if near else geom
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint_2D(*centre[pid])
        for part in polygon_parts(rest, tiny):
            if pid not in mains and part.Contains(pt):
                mains[pid] = part
            else:
                fragments.append(part)

    merged, alone = _attach_fragments(mains, fragments, 1e-3 * np.sqrt(reference.cell_area))
    out.extend((int(patch_label[pid]), g) for pid, g in merged.items())
    next_id = max(0, int(labels.max())) + 1
    for k, g in enumerate(alone):
        out.append((next_id + k, g))
    predefined.n_strips = len(alone)
    return out, len(alone)


def shared_border(a: ogr.Geometry, b: ogr.Geometry, tol: float) -> float:
    """Length of the border of ``a`` lying on ``b``; 0 when they only touch at a point."""
    inter = a.Boundary().Intersection(b.Boundary().Buffer(tol, 2))
    length = inter.Length() if inter is not None and not inter.IsEmpty() else 0.0
    return length if length > 10.0 * tol else 0.0


def _attach_fragments(
    mains: Dict[int, ogr.Geometry], fragments: List[ogr.Geometry], tol: float
) -> Tuple[Dict[int, ogr.Geometry], List[ogr.Geometry]]:
    """
    Give every fragment of a cut cell to the polygon sharing the longest border with it,
    directly or through other fragments. Returns the polygons and the isolated fragments.
    """
    pids = list(mains)
    result = {p: mains[p] for p in pids}
    if not fragments:
        return result, []
    main_index = _EnvelopeIndex([mains[p] for p in pids])
    frag_index = _EnvelopeIndex(fragments)
    owner: List[Optional[int]] = [None] * len(fragments)
    pending = list(range(len(fragments)))
    links = {}
    borders: Dict[int, ogr.Geometry] = {}
    for i in pending:
        g = fragments[i]
        links[i] = {}
        halo = _box(g, 2.0 * tol)
        for k in main_index.near(g, tol):
            # only the piece of the neighbour around the fragment is needed
            if k not in borders:
                borders[k] = mains[pids[k]].Boundary()
            piece = borders[k].Intersection(halo)
            if piece is None or piece.IsEmpty():
                continue
            length = g.Boundary().Intersection(piece.Buffer(tol, 2)).Length()
            if length > 10.0 * tol:
                links[i][pids[k]] = length
    while pending:
        step = []
        for i in pending:
            score = dict(links[i])
            for j in frag_index.near(fragments[i], tol):
                if j != i and owner[j] is not None:
                    s = shared_border(fragments[i], fragments[j], tol)
                    if s > 0:
                        score[owner[j]] = score.get(owner[j], 0.0) + s
            if score:
                step.append((i, max(score, key=lambda p: (score[p], -p))))
        if not step:
            break
        for i, p in step:
            owner[i] = p
        pending = [i for i in pending if owner[i] is None]

    alone = [fragments[i] for i in pending]
    by_owner: Dict[int, List[int]] = {}
    for i, p in enumerate(owner):
        if p is not None:
            by_owner.setdefault(p, []).append(i)
    for p, members in by_owner.items():
        parts = polygon_parts(union_all([result[p]] + [fragments[i] for i in members]))
        parts.sort(key=lambda g: -g.GetArea())
        result[p] = parts[0]
        alone.extend(parts[1:])
    return result, alone


def _box(geom: ogr.Geometry, pad: float) -> ogr.Geometry:
    x0, x1, y0, y1 = geom.GetEnvelope()
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in ((x0 - pad, y0 - pad), (x1 + pad, y0 - pad), (x1 + pad, y1 + pad),
                 (x0 - pad, y1 + pad), (x0 - pad, y0 - pad)):
        ring.AddPoint_2D(x, y)
    box = ogr.Geometry(ogr.wkbPolygon)
    box.AddGeometry(ring)
    return box


def _polygonize(ids: np.ndarray, reference):
    """(id, polygon) of every patch of ``ids`` (> 0)."""
    rows, cols = ids.shape
    mem = gdal.GetDriverByName("MEM")
    ds = mem.Create("", cols, rows, 1, gdal.GDT_Int32)
    ds.SetGeoTransform(reference.geotransform)
    band = ds.GetRasterBand(1)
    band.WriteArray(ids.astype(np.int32))
    mds = mem.Create("", cols, rows, 1, gdal.GDT_Byte)
    mds.SetGeoTransform(reference.geotransform)
    mds.GetRasterBand(1).WriteArray((ids > 0).astype(np.uint8))
    vds = memory_vector("z")
    layer = vds.CreateLayer("z", geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(band, mds.GetRasterBand(1), layer, 0)
    for f in layer:
        yield int(f.GetField(0)), f.GetGeometryRef().Clone()
