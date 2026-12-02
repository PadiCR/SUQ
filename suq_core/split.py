# -*- coding: utf-8 -*-
"""
Division of slope units with the polygons of another layer (lithology, land use, ...).

Every slope unit is divided on its own, so pieces of different units are never joined. All
the borders inside a unit are noded together and the resulting faces are the pieces: they
cover the unit exactly, without gaps or overlaps.

  - Contiguous faces with the same values of the chosen fields form one piece; patches that
    do not touch stay separate pieces.
  - The part of the unit outside the split polygons is a piece without values.
  - A piece smaller than the minimum size joins the piece of the same unit it shares the
    longest border with (smallest first) and the values of both are kept, largest area first.
"""

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

from osgeo import ogr

from .predefined import (
    _box,
    _EnvelopeIndex,
    clean_polygon,
    polygon_area,
    polygon_parts,
    shared_border,
    union_all,
)

# faces smaller than this (m^2) are digitizing noise: they join a neighbour and their values
# are not kept
SLIVER_AREA = 1.0
JOIN = ", "


@dataclass
class Piece:
    """A piece of a slope unit; ``values`` gives the area (m^2) covered by each value tuple."""

    geometry: ogr.Geometry
    values: Dict[Tuple[Hashable, ...], float] = field(default_factory=dict)

    @property
    def area(self) -> float:
        return self.geometry.GetArea()

    def joined(self, n_fields: int) -> List[Optional[str]]:
        """One text per field: its distinct values, largest area first; None if empty."""
        out: List[Optional[str]] = []
        for k in range(n_fields):
            areas: Dict[str, float] = {}
            for tup, area in self.values.items():
                if tup[k] is not None and str(tup[k]) != "":
                    areas[str(tup[k])] = areas.get(str(tup[k]), 0.0) + area
            names = sorted(areas, key=lambda v: (-areas[v], v))
            out.append(JOIN.join(names) if names else None)
        return out


class Splitter:
    """
    ``features`` are ``(geometry, values)``: the polygons that divide the units and the values
    of the chosen fields (an empty tuple when no field was chosen). Polygons with the same
    values count as one; without fields, every polygon counts on its own.
    """

    def __init__(self, features: Sequence[Tuple[ogr.Geometry, Tuple[Hashable, ...]]], tol: float = 1e-3):
        self.geoms: List[ogr.Geometry] = []
        self.values: List[Tuple[Hashable, ...]] = []
        self.keys: List[Hashable] = []
        self.tol = tol
        for i, (geom, values) in enumerate(features):
            g = clean_polygon(geom)
            if g is None:
                continue
            for part in polygon_parts(g):
                self.geoms.append(part)
                self.values.append(tuple(values))
                self.keys.append(tuple(values) if values else i)
        self.index = _EnvelopeIndex(self.geoms)

    def split(self, unit: ogr.Geometry, min_area: float) -> List[Piece]:
        """Pieces of a (single part) slope unit, largest first. Never empty."""
        near = [i for i in self.index.near(unit) if self.geoms[i].Intersects(unit)]
        if not near:
            return [Piece(unit.Clone())]
        pieces = self._faces(unit, near)
        if len(pieces) > 1:
            pieces = self._merge_small(pieces, min_area)
        # a unit that ends up whole keeps its original geometry
        if len(pieces) == 1:
            pieces[0].geometry = unit.Clone()
        pieces.sort(key=lambda p: -p.area)
        return pieces

    def _faces(self, unit: ogr.Geometry, near: Sequence[int]) -> List[Piece]:
        box = _box(unit, 1.0 + 10.0 * self.tol)
        clipped = [self.geoms[i].Intersection(box) for i in near]
        lines = ogr.Geometry(ogr.wkbMultiLineString)
        for i in near:
            _add_lines(lines, self.geoms[i].Boundary().Intersection(box))
        noded = unit.Boundary().Union(lines) if lines.GetGeometryCount() else unit.Boundary()
        net = ogr.Geometry(ogr.wkbMultiLineString)
        _add_lines(net, noded)
        faces = polygon_parts(net.Polygonize())

        groups: Dict[frozenset, List[ogr.Geometry]] = {}
        group_values: Dict[frozenset, set] = {}
        for face in faces:
            pt = face.PointOnSurface()
            if not unit.Contains(pt):
                continue
            inside = [i for i, c in zip(near, clipped) if c.Contains(pt)]
            key = frozenset(self.keys[i] for i in inside)
            groups.setdefault(key, []).append(face)
            group_values[key] = {self.values[i] for i in inside}
        pieces: List[Piece] = []
        for key, members in groups.items():
            for part in polygon_parts(union_all(members)):
                area = part.GetArea()
                vals = group_values[key] if area >= SLIVER_AREA else ()
                pieces.append(Piece(part, {v: area for v in vals if v}))
        # numerical failure: leave the unit whole rather than lose a part of it
        total = sum(p.area for p in pieces)
        if not pieces or abs(total - unit.GetArea()) > 1e-6 * unit.GetArea() + 1e-6:
            values: Dict[Tuple[Hashable, ...], float] = {}
            for i, c in zip(near, clipped):
                area = polygon_area(c.Intersection(unit))
                if self.values[i] and area >= SLIVER_AREA:
                    values[self.values[i]] = values.get(self.values[i], 0.0) + area
            return [Piece(unit.Clone(), values)]
        return pieces

    def _merge_small(self, pieces: List[Piece], min_area: float) -> List[Piece]:
        limit = max(float(min_area), SLIVER_AREA)
        pieces = list(pieces)
        while len(pieces) > 1:
            pieces.sort(key=lambda p: p.area)
            small = pieces[0]
            if small.area >= limit:
                break
            rest = pieces[1:]
            near = _EnvelopeIndex([p.geometry for p in rest]).near(small.geometry, self.tol)
            scored = sorted(
                ((shared_border(small.geometry, rest[k].geometry, self.tol), k) for k in near),
                reverse=True,
            )
            target = None
            for length, k in scored:
                if length <= 0:
                    break
                both = polygon_parts(union_all([small.geometry, rest[k].geometry]))
                if len(both) == 1:
                    target = k
                    break
            if target is None:        # should not happen: a unit is one connected polygon
                break
            other = rest[target]
            other.geometry = both[0]
            for tup, area in small.values.items():
                other.values[tup] = other.values.get(tup, 0.0) + area
            pieces = rest
        return pieces


def _add_lines(multi: ogr.Geometry, geom: Optional[ogr.Geometry]) -> None:
    """Append the lines of any geometry to a multilinestring."""
    if geom is None or geom.IsEmpty():
        return
    kind = ogr.GT_Flatten(geom.GetGeometryType())
    if kind == ogr.wkbLineString:
        multi.AddGeometry(geom)
    elif kind in (ogr.wkbMultiLineString, ogr.wkbGeometryCollection):
        for i in range(geom.GetGeometryCount()):
            _add_lines(multi, geom.GetGeometryRef(i))
