# -*- coding: utf-8 -*-
"""
SUQ Split Slope Units algorithm: divide slope units with the polygons of another layer.
"""

import os

import numpy as np
from osgeo import gdal, ogr, osr
from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingOutputNumber,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterVectorDestination,
    QgsUnitTypes,
)

from .base_algorithm import SUQBaseAlgorithm
from ..suq_core.dem_io import (
    AREA_FIELD,
    CLASS_FIELD,
    _field_type,
    _ogr_driver_for_path,
    add_unique_field,
    write_raster,
)
from ..suq_core.predefined import PREDEFINED_BASE, clean_polygon, memory_vector, polygon_parts
from ..suq_core.split import Splitter

MORPHOMETRY = ("cv", "mean_elev", "mean_slope", "mean_asp")


class SUQSplitAlgorithm(SUQBaseAlgorithm):
    """Divide slope units with a polygon layer, keeping the fields chosen by the user."""

    INPUT_SU = "INPUT_SU"
    SPLIT = "SPLIT"
    FIELDS = "FIELDS"
    MINSIZE = "MINSIZE"
    DEM = "DEM"
    OUTPUT_VECTOR = "OUTPUT_VECTOR"
    OUTPUT_RASTER = "OUTPUT_RASTER"
    N_SPLIT = "N_SPLIT"
    N_PIECES = "N_PIECES"

    PARAM_HELP = {
        "INPUT_SU": "Polygons of the slope units, for example the vector output of Clean Slope "
        "Units. Alluvial plains, water bodies and predefined units are not divided.",
        "SPLIT": "Polygons that divide the slope units: lithology, land use, fault zones...",
        "FIELDS": "Fields of the split polygons added to the slope units. Polygons with the "
        "same values in these fields count as one: there is no border between them. Without "
        "fields, every polygon divides the units.",
        "MINSIZE": "A piece smaller than this area (m²) is not separated: it joins the piece of "
        "the same slope unit sharing the longest border, and the values of both are kept, "
        "separated by commas.",
        "DEM": "Optional. With it, the morphometric attributes of the pieces are calculated "
        "again and the raster can be written. Without it, the pieces of a divided unit have "
        "no morphometric attributes.",
        "OUTPUT_VECTOR": "Divided slope units: su_id is the slope unit they come from, part "
        "numbers the pieces of a slope unit, and split_id is unique for every piece.",
        "OUTPUT_RASTER": "Raster of split_id (needs the DEM). Plains, water bodies and "
        "predefined units keep their negative values.",
    }

    def name(self):
        return "split"

    def displayName(self):
        return "6. Split Slope Units"

    def group(self):
        return "Slope Units"

    def groupId(self):
        return "slope_units"

    def shortHelpString(self):
        return (
            "Divides slope units with the polygons of another layer (lithology, land use, "
            "fault zones drawn as polygons...) and adds the chosen fields to the pieces.\n\n"
            "Every slope unit keeps its su_id and is divided on its own: pieces of different "
            "slope units are never joined, pieces that do not touch are separate, and no slope "
            "unit is lost. Slope units outside the split polygons stay as they are, with those "
            "fields empty.\n\n"
            "A piece smaller than the minimum size joins the piece of the same slope unit it "
            "shares the longest border with; their values are kept together, separated by "
            "commas, largest area first. Overlapping split polygons also give joined values. "
            "Faces under 1 m² are taken as digitizing noise and their values are ignored.\n\n"
            "Run it last: Clean Slope Units would join the pieces again."
        )

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_SU, "Input Slope Units Vector", types=[QgsProcessing.TypeVectorPolygon]
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.SPLIT, "Split polygons", types=[QgsProcessing.TypeVectorPolygon]
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.FIELDS,
                "Fields of the split polygons to keep",
                parentLayerParameterName=self.SPLIT,
                allowMultiple=True,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MINSIZE,
                "Minimum size of the pieces (m²)",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=25000.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.DEM, "Digital Elevation Model (DEM)", optional=True
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT_VECTOR, "Output Split Slope Units Vector"
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_RASTER,
                "Output Split Slope Units Raster (needs the DEM)",
                optional=True,
                createByDefault=False,
            )
        )
        self.addOutput(QgsProcessingOutputNumber(self.N_SPLIT, "Slope units divided"))
        self.addOutput(QgsProcessingOutputNumber(self.N_PIECES, "Slope units after the split"))

    def processAlgorithm(self, parameters, context, feedback):
        su_source = self.parameterAsSource(parameters, self.INPUT_SU, context)
        split_source = self.parameterAsSource(parameters, self.SPLIT, context)
        if su_source is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.INPUT_SU))
        if split_source is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.SPLIT))
        # parameterAsFields is deprecated since QGIS 3.34, where parameterAsStrings appears
        read_fields = getattr(self, "parameterAsStrings", None) or self.parameterAsFields
        fields = read_fields(parameters, self.FIELDS, context)
        minsize = self.parameterAsDouble(parameters, self.MINSIZE, context)
        dem_layer = self.parameterAsRasterLayer(parameters, self.DEM, context)
        out_vector = self.parameterAsOutputLayer(parameters, self.OUTPUT_VECTOR, context)
        out_raster = self.parameterAsOutputLayer(parameters, self.OUTPUT_RASTER, context)
        if out_raster and dem_layer is None:
            raise QgsProcessingException("The raster output needs the DEM.")

        crs = su_source.sourceCrs()
        if crs.isValid() and crs.mapUnits() != QgsUnitTypes.DistanceMeters:
            raise QgsProcessingException(
                "The slope units must be in a projected coordinate system with units in metres."
            )
        if dem_layer is not None and crs.isValid() and dem_layer.crs().isValid() and dem_layer.crs() != crs:
            feedback.pushWarning(
                "The DEM and the slope units have different coordinate systems: the raster and "
                "the morphometric attributes are only right if they overlap."
            )

        su_fields = [f.name() for f in su_source.fields()]
        lower = {n.lower(): n for n in su_fields}
        id_field = lower.get("su_id")
        class_field = lower.get(CLASS_FIELD)
        if id_field is None:
            feedback.pushWarning("The slope units have no su_id field: their order is used instead.")

        splitter = Splitter(
            [
                (geom, tuple(attrs.get(f) for f in fields))
                for _, geom, attrs in self.read_polygons(split_source, crs, context)
            ]
        )
        units = self.read_polygons(su_source, crs, context)
        feedback.pushInfo(f"{len(units)} slope units, {len(splitter.geoms)} split polygons.")

        # (geometry, attributes, su_id, part, split_id, joined values, divided)
        rows = []
        n_split = n_joined = split_id = 0
        parts_of = {}
        for k, (fid, geom, attrs) in enumerate(units):
            if feedback.isCanceled():
                return {}
            su_id = attrs.get(id_field) if id_field else k + 1
            if su_id is None:
                su_id = k + 1
            singles = polygon_parts(clean_polygon(geom))
            left_out = (
                attrs.get(class_field) not in (None, "Slope unit")
                if class_field
                else isinstance(su_id, (int, float)) and su_id <= 0
            )
            if left_out:
                value = int(su_id) if isinstance(su_id, (int, float)) and su_id < 0 else 0
                for g in singles:
                    rows.append((g, attrs, su_id, 1, value, [None] * len(fields), False))
                continue
            pieces = [p for g in singles for p in splitter.split(g, minsize)]
            divided = len(pieces) > 1
            n_split += divided
            for p in pieces:
                parts_of[su_id] = parts_of.get(su_id, 0) + 1
                split_id += 1
                joined = p.joined(len(fields))
                n_joined += len(p.values) > 1
                rows.append((p.geometry, attrs, su_id, parts_of[su_id], split_id, joined, divided))
            if k % 200 == 0:
                feedback.setProgress(int(80 * (k + 1) / max(1, len(units))))

        labels = stats = None
        if dem_layer is not None:
            dem_data, valid, slope_rad, _, sin_a, cos_a, *_ = self.load_dem_and_terrain(
                dem_layer.source()
            )
            labels = self._rasterize([(r[0], r[4]) for r in rows], dem_data)
            labels[~valid] = 0
            stats = self.build_morphometric_attributes(
                labels, dem_data.array, slope_rad, sin_a, cos_a, dem_data.cell_area
            )

        self._write(out_vector, crs, su_fields, units, fields, rows, stats, id_field, class_field)
        results = {self.OUTPUT_VECTOR: out_vector, self.N_SPLIT: n_split, self.N_PIECES: split_id}
        if out_raster:
            write_raster(out_raster, labels, dem_data, nodata=0, gdal_dtype=gdal.GDT_Int32)
            results[self.OUTPUT_RASTER] = out_raster
        feedback.pushInfo(
            f"{n_split} slope units divided; {split_id} slope units in the result, "
            f"{n_joined} of them with joined values."
        )
        feedback.setProgress(100)
        return results

    @staticmethod
    def _rasterize(polygons, reference):
        """Labels on the grid of the DEM; predefined units take every cell they touch."""
        rows, cols = reference.shape
        ds = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Int32)
        ds.SetGeoTransform(reference.geotransform)
        if reference.projection:
            ds.SetProjection(reference.projection)
        for touched in (False, True):
            vds = memory_vector("s")
            srs = osr.SpatialReference()
            if reference.projection:
                srs.ImportFromWkt(reference.projection)
            layer = vds.CreateLayer("s", srs=srs if reference.projection else None)
            layer.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
            for geom, value in polygons:
                if (value < PREDEFINED_BASE) != touched:
                    continue
                f = ogr.Feature(layer.GetLayerDefn())
                f.SetField("v", int(value))
                f.SetGeometry(geom)
                layer.CreateFeature(f)
            if layer.GetFeatureCount():
                options = ["ATTRIBUTE=v"] + (["ALL_TOUCHED=TRUE"] if touched else [])
                gdal.RasterizeLayer(ds, [1], layer, options=options)
                if touched:
                    gdal.RasterizeLayer(ds, [1], layer, options=["ATTRIBUTE=v"])
        return ds.GetRasterBand(1).ReadAsArray().astype(np.int32)

    @staticmethod
    def _write(path, crs, su_fields, units, fields, rows, stats, id_field, class_field):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        driver = ogr.GetDriverByName(_ogr_driver_for_path(path))
        if os.path.exists(path):
            driver.DeleteDataSource(path)
        srs = None
        if crs.isValid():
            srs = osr.SpatialReference()
            srs.ImportFromWkt(crs.toWkt())
        ds = driver.CreateDataSource(path)
        layer = ds.CreateLayer("slope_units", srs=srs, geom_type=ogr.wkbPolygon)

        own = ["su_id", "part", "split_id", AREA_FIELD]
        for name, ftype in zip(own, (ogr.OFTInteger64, ogr.OFTInteger, ogr.OFTInteger, ogr.OFTReal)):
            if name == "su_id" and id_field:
                ftype = _field_type([r[2] for r in rows])
            layer.CreateField(ogr.FieldDefn(name, ftype))
        copied = {}
        for name in su_fields:
            if name.lower() in ("fid", "ogc_fid", AREA_FIELD) or name == id_field:
                continue
            copied[name] = add_unique_field(layer, name, _field_type([a.get(name) for _, _, a in units]))
        known = {n.lower(): i for n, i in copied.items()}
        morph = {}
        for name in MORPHOMETRY:
            if name in known:
                morph[name] = known[name]
            elif stats is not None:
                morph[name] = add_unique_field(layer, name, ogr.OFTReal)
        added = [add_unique_field(layer, name, ogr.OFTString) for name in fields]

        defn = layer.GetLayerDefn()
        use_tx = bool(ds.TestCapability(ogr.ODsCTransactions))
        if use_tx:
            ds.StartTransaction()
        for geom, attrs, su_id, part, split_id, joined, divided in rows:
            feat = ogr.Feature(defn)
            for index, value in zip(range(4), (su_id, part, split_id, geom.GetArea())):
                feat.SetField(index, value)
            for name, index in copied.items():
                value = attrs.get(name)
                if value is not None and not (divided and index in morph.values()):
                    feat.SetField(index, value)
            # the statistics of a unit that was not divided are still right
            if stats is not None and split_id in stats:
                for name, index in morph.items():
                    if divided or not feat.IsFieldSetAndNotNull(index):
                        feat.SetField(index, stats[split_id][name])
            for index, value in zip(added, joined):
                if value is not None:
                    feat.SetField(index, value)
            feat.SetGeometry(geom)
            layer.CreateFeature(feat)
        if use_tx:
            ds.CommitTransaction()
        layer = None
        ds = None
