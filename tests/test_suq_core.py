# -*- coding: utf-8 -*-
r"""
Unit and integration tests for SUQ core engine and QGIS Processing provider.
Run with:
  "C:\OSGeo4W\bin\python-qgis-ltr.bat" -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np
from osgeo import gdal, ogr, osr

# Allow importing SUQ as a package when run from SUQ/
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from SUQ.suq_core.dem_io import RasterData, polygonize_labels, read_raster, write_raster
from SUQ.suq_core.terrain import compute_slope_aspect, detect_alluvial_plains, aspect_cover_mask
from SUQ.suq_core.hydrology import prepare_hydro_grid, extract_half_basins
from SUQ.suq_core.slope_units import (
    create_slope_units,
    clump_labels,
    CachedHalfBasins,
    enforce_nesting,
    nest_layers,
    threshold_schedule,
    build_basin_hierarchy,
    create_nested_slope_units,
)
from SUQ.suq_core.watershed import prepare_watershed_grid, watershed_half_basins
from SUQ.suq_core.grass_backend import GrassHalfBasinProvider, find_grass_command
from SUQ.suq_core.cleaning import clean_slope_units
from SUQ.suq_core.metrics import compute_segmentation_metrics, compute_f_scores
from SUQ.suq_core.optimize import optimize_slope_units


def make_synthetic_dem(rows: int = 80, cols: int = 80, cell_size: float = 25.0):
    """
    Create a synthetic mountain valley DEM (2000m x 2000m at 25m resolution)
    with a central N-S river valley, E-W side tributaries, and a flat southern plain.
    """
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    # V-shaped main valley centered at col=40 sloping down toward row=rows-1
    dist_center = np.abs(x - cols * 0.5) * cell_size
    valley_slope = (rows - y) * 3.0
    ridge_height = 0.25 * dist_center + 40.0 * np.sin(y / 8.0) * (dist_center / 1000.0)
    dem = 100.0 + valley_slope + ridge_height

    # Add a flat alluvial plain at the bottom 12 rows
    dem[-12:, :] = 100.0 + np.linspace(2.0, 0.0, 12)[:, None]

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32632)  # WGS84 / UTM zone 32N (meters)
    gt = (500000.0, cell_size, 0.0, 4800000.0, 0.0, -cell_size)
    return RasterData(array=dem, geotransform=gt, projection=srs.ExportToWkt(), nodata=-9999.0)


class TestSUQCore(unittest.TestCase):
    def setUp(self):
        self.dem_data = make_synthetic_dem(80, 80, 25.0)
        self.valid = np.ones(self.dem_data.shape, dtype=bool)
        (
            self.slope_rad,
            self.aspect_rad,
            self.sin_a,
            self.cos_a,
            self.nx,
            self.ny,
            self.nz,
        ) = compute_slope_aspect(
            self.dem_data.array,
            self.dem_data.cell_size_x,
            self.dem_data.cell_size_y,
            valid_mask=self.valid,
        )
        self.hydro = prepare_hydro_grid(
            self.dem_data.array,
            self.valid,
            self.dem_data.cell_size_x,
            self.dem_data.cell_size_y,
        )

    def test_hydrology_and_half_basins(self):
        # Flow accumulation should be >= 1 everywhere and max at valley outlet
        self.assertGreaterEqual(self.hydro.acc.min(), 1.0)
        self.assertGreater(self.hydro.acc.max(), 500.0)

        hb = extract_half_basins(self.hydro, thresh_cells=50.0)
        self.assertEqual(hb.shape, self.dem_data.shape)
        self.assertGreaterEqual(hb.max(), 2)
        # Cells that leave the DEM without reaching a channel have no half-basin (0),
        # as in r.watershed (here: the flat plain along the southern edge).
        self.assertGreater(np.count_nonzero(hb > 0), 0.6 * hb.size)
        self.assertTrue(np.all(hb[:60, :] > 0))

        # Every half-basin must be one contiguous patch (8-connected): the left/right
        # bank rule must not flip sides along a bending channel.
        from scipy import ndimage

        fragments = sum(
            ndimage.label(hb == v, structure=np.ones((3, 3), dtype=bool))[1]
            for v in np.unique(hb[hb > 0])
        )
        self.assertLessEqual(fragments, int(1.2 * hb.max()) + 1)

    def test_two_sided_valley_is_split_along_the_thalweg(self):
        # Straight N-S valley whose channel head lies well inside the DEM: the area above
        # the head must still be split into a west and an east side (thalweg extension).
        rows, cols = 60, 61
        y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
        dem = (rows - y) * 2.0 + np.abs(x - 30) * 5.0
        valid = np.ones(dem.shape, dtype=bool)
        hydro = prepare_hydro_grid(dem, valid, 10.0, 10.0)
        hb = extract_half_basins(hydro, thresh_cells=600.0)
        west = hb[5:50, 5:25]
        east = hb[5:50, 36:56]
        self.assertEqual(np.unique(west).size, 1)
        self.assertEqual(np.unique(east).size, 1)
        self.assertGreater(west[0, 0], 0)
        self.assertGreater(east[0, 0], 0)
        self.assertNotEqual(west[0, 0], east[0, 0])

    def test_schedule_clump_and_cover_mask(self):
        # Same sequence as r.slopeunits.create: thc = int(thc - thc / rf) while thc >= rf
        self.assertEqual(threshold_schedule(1000.0, 10.0, rf=2, maxiteration=20), [100, 50, 25, 12, 6, 3])

        values = np.array([[5, 5, 7], [7, 5, 7], [5, 0, 7]])
        labels, n = clump_labels(values, values > 0)
        self.assertEqual(n, 4)
        self.assertEqual(labels[2, 1], 0)
        self.assertEqual(labels[0, 0], labels[1, 1])
        self.assertNotEqual(labels[1, 0], labels[0, 2])   # same value, not 4-connected
        self.assertNotEqual(labels[2, 0], labels[0, 0])

        valid = np.ones((6, 6), dtype=bool)
        valid[0, 0] = False
        cover = aspect_cover_mask(valid)
        self.assertFalse(cover[0, :].any())
        self.assertFalse(cover[1, 1])
        self.assertTrue(cover[3, 3])

    def test_create_with_external_half_basins(self):
        # The loop accepts half-basins from any engine (e.g. GRASS r.watershed)
        calls = []

        def provider(thc):
            calls.append(thc)
            hb = np.ones(self.dem_data.shape, dtype=np.int32)
            hb[:, 40:] = 2
            return hb

        res = create_slope_units(
            hydro=None,
            valid_mask=self.valid,
            half_basin_provider=provider,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=25000.0,
            cvmin=0.99,
            rf=2,
            maxiteration=15,
        )
        self.assertEqual(calls, [640])
        self.assertEqual(res.n_units, 2)
        self.assertTrue(np.all(res.labels > 0))

    def test_auto_plains_detection(self):
        plains = detect_alluvial_plains(
            self.slope_rad,
            self.dem_data.cell_area,
            slope_thresh_deg=2.0,
            min_plain_area_m2=50000.0,
            valid_mask=self.valid,
        )
        # Southern flat rows should be detected as plains
        self.assertTrue(np.any(plains[-10:, :]))
        # Steep upper ridges should NOT be plains
        self.assertFalse(np.any(plains[:20, :10]))

    def test_create_slope_units_and_areamax(self):
        res_classic = create_slope_units(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=25000.0,
            cvmin=0.25,
            rf=2,
            maxiteration=15,
        )
        self.assertGreater(res_classic.n_units, 1)
        self.assertTrue(np.all(res_classic.labels > 0))
        # Like r.clump: IDs are 1..K and every unit is a single 4-connected patch
        self.assertEqual(res_classic.n_units, int(res_classic.labels.max()))
        _, n_patches = clump_labels(res_classic.labels, res_classic.labels > 0)
        self.assertEqual(n_patches, res_classic.n_units)

        # Test areamax cap forces finer subdivision
        res_capped = create_slope_units(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=25000.0,
            cvmin=0.5,
            rf=2,
            maxiteration=15,
            areamax=150000.0,
        )
        self.assertGreaterEqual(res_capped.n_units, res_classic.n_units)

        # Test 3D normal variance
        res_3d = create_slope_units(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=25000.0,
            cvmin=0.25,
            rf=2,
            maxiteration=15,
            use_3d_normal=True,
        )
        self.assertGreater(res_3d.n_units, 1)

    def test_clean_and_metrics(self):
        res = create_slope_units(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=10000.0,
            cvmin=0.15,
            rf=2,
            maxiteration=15,
        )
        cleaned = clean_slope_units(
            res.labels,
            cell_area=self.dem_data.cell_area,
            cleansize=25000.0,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            method="detailed",
        )
        self.assertGreater(cleaned.max(), 0)
        self.assertLessEqual(cleaned.max(), res.n_units)

        m = compute_segmentation_metrics(cleaned, self.sin_a, self.cos_a, self.dem_data.cell_area)
        self.assertGreaterEqual(m.v_fin, 0.0)
        self.assertLessEqual(m.v_fin, 1.0)
        self.assertGreaterEqual(m.i_fin, -1.0)
        self.assertLessEqual(m.i_fin, 1.0)
        self.assertGreater(m.n_edges, 0)

        f = compute_f_scores([0.1, 0.3, 0.5], [0.2, 0.4, 0.6])
        self.assertAlmostEqual(float(f[0]), 2.0)
        self.assertAlmostEqual(float(f[2]), 0.0)

    def test_cached_half_basins(self):
        calls = []

        def provider(thc):
            calls.append(thc)
            return np.full((4, 4), thc, dtype=np.int32)

        cache = CachedHalfBasins(provider)
        self.assertEqual(int(cache(7)[0, 0]), 7)
        cache(9)
        cache(7)
        self.assertEqual(calls, [7, 9])
        # a tiny budget keeps only the most recent raster
        small = CachedHalfBasins(provider, max_bytes=1)
        small(1), small(2), small(1)
        self.assertEqual(calls, [7, 9, 1, 2, 1])

    def test_enforce_nesting(self):
        fine = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 0]])
        # coarse unit boundary cuts through fine unit 2 (one cell belongs to coarse 20)
        coarse = np.array([[10, 10, 10, 10], [10, 10, 10, 20], [20, 20, 20, 20], [20, 20, 20, 0]])
        nested, parent_map, moved = enforce_nesting(fine, coarse)
        self.assertEqual(nested[3, 3], 0)
        self.assertAlmostEqual(moved, 1.0 / 15.0)
        self.assertEqual(set(parent_map), {1, 2, 3, 4})
        for fid, pid in parent_map.items():
            self.assertTrue(np.all(nested[fine == fid] == pid))
        self.assertEqual(parent_map[1], parent_map[2])
        self.assertEqual(parent_map[3], parent_map[4])
        self.assertNotEqual(parent_map[1], parent_map[3])

        # already nested layers are not changed
        same, _, moved = enforce_nesting(fine, np.where(fine > 0, (fine + 1) // 2, 0))
        self.assertEqual(moved, 0.0)
        self.assertEqual(np.unique(same[same > 0]).size, 2)

    def test_nested_layers_from_exact_loop(self):
        grid = prepare_watershed_grid(
            self.dem_data.array, self.valid, self.dem_data.cell_size_x, self.dem_data.cell_size_y
        )
        provider = CachedHalfBasins(lambda thc: watershed_half_basins(grid, thc))
        raw = [
            create_slope_units(
                hydro=None,
                valid_mask=self.valid,
                half_basin_provider=provider,
                sin_a=self.sin_a,
                cos_a=self.cos_a,
                nx=self.nx,
                ny=self.ny,
                nz=self.nz,
                cell_area=self.dem_data.cell_area,
                thresh=400000.0,
                areamin=25000.0,
                cvmin=cv,
                rf=2,
                maxiteration=15,
            ).labels
            for cv in (0.1, 0.3, 0.6)
        ]
        layers = nest_layers(raw)
        self.assertEqual(len(layers), 3)
        self.assertTrue(np.array_equal(layers[0][0], raw[0]))      # base layer untouched
        self.assertEqual(layers[-1][1], {})
        for (fine, parent_map, _), (coarse, _, _) in zip(layers[:-1], layers[1:]):
            self.assertGreaterEqual(fine.max(), coarse.max())
            self.assertTrue(np.all(coarse[self.valid] > 0))
            for fid, pid in parent_map.items():
                self.assertTrue(np.all(coarse[fine == fid] == pid))

    def test_optimize_with_r_watershed_port(self):
        grid = prepare_watershed_grid(
            self.dem_data.array, self.valid, self.dem_data.cell_size_x, self.dem_data.cell_size_y
        )
        opt = optimize_slope_units(
            hydro=None,
            valid_mask=self.valid,
            half_basin_provider=lambda thc: watershed_half_basins(grid, thc),
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            cvmin_range=(0.1, 0.4),
            areamin_range=(20000.0, 80000.0),
            epsilon_cv=0.1,
            epsilon_area=30000.0,
            rf=2,
            maxiteration=12,
            cleansize=10000.0,
        )
        self.assertGreaterEqual(len(opt.candidates), 9)
        self.assertEqual(opt.candidates[0].f_score, opt.best_f)
        self.assertTrue(np.all(opt.best_labels[self.valid] > 0))
        # the reported optimum is reproducible with a plain delineation
        again = create_slope_units(
            hydro=None,
            valid_mask=self.valid,
            half_basin_provider=lambda thc: watershed_half_basins(grid, thc),
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            areamin=opt.best_areamin,
            cvmin=opt.best_cvmin,
            rf=2,
            maxiteration=12,
        )
        self.assertTrue(np.array_equal(again.labels, opt.best_labels))

    def test_strict_nested_hierarchy(self):
        hierarchy = build_basin_hierarchy(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            min_stop_area=25000.0,
            rf=2,
            maxiteration=15,
        )
        layers = create_nested_slope_units(
            hierarchy, cvmin_levels=[0.1, 0.3, 0.6], areamin=25000.0
        )
        self.assertEqual(len(layers), 3)
        cv0, lbl0, parent0 = layers[0]
        cv1, lbl1, _ = layers[1]
        # Number of units must decrease (or stay equal) as cvmin increases
        self.assertGreaterEqual(lbl0.max(), lbl1.max())

        # Verify every pixel in Layer 0 maps to its exact parent_su in Layer 1!
        for fine_id, parent_id in parent0.items():
            mask = lbl0 == fine_id
            coarser_ids = np.unique(lbl1[mask])
            self.assertEqual(len(coarser_ids), 1)
            self.assertEqual(int(coarser_ids[0]), parent_id)

    def test_optimize_and_gdal_io(self):
        opt = optimize_slope_units(
            hydro=self.hydro,
            sin_a=self.sin_a,
            cos_a=self.cos_a,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            cell_area=self.dem_data.cell_area,
            thresh=400000.0,
            cvmin_range=(0.1, 0.4),
            areamin_range=(20000.0, 80000.0),
            epsilon_cv=0.05,
            epsilon_area=15000.0,
            rf=2,
            maxiteration=12,
            cleansize=10000.0,
        )
        self.assertGreater(len(opt.candidates), 0)
        self.assertGreater(opt.best_cleaned_labels.max(), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = os.path.join(tmpdir, "su.tif")
            gpkg_path = os.path.join(tmpdir, "su.gpkg")
            write_raster(tif_path, opt.best_cleaned_labels, self.dem_data)
            read_back = read_raster(tif_path, dtype=np.int32)
            self.assertTrue(np.array_equal(read_back.array, opt.best_cleaned_labels))
            polygonize_labels(opt.best_cleaned_labels, self.dem_data, gpkg_path)
            self.assertTrue(os.path.exists(gpkg_path))

            # every polygon carries its own area, and the areas add up to the labelled area
            from osgeo import ogr

            ds = ogr.Open(gpkg_path)
            areas = [f.GetField("area_m2") for f in ds.GetLayer(0)]
            ds = None
            self.assertTrue(all(a is not None and a > 0 for a in areas))
            self.assertAlmostEqual(
                sum(areas),
                float(np.count_nonzero(opt.best_cleaned_labels)) * self.dem_data.cell_area,
                places=3,
            )


def make_rough_dem(rows: int = 70, cols: int = 90, cell_size: float = 10.0):
    """Synthetic terrain without flat areas or equal neighbours (two valleys plus relief)."""
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    dem = (
        500.0
        + (rows - y) * 1.7
        + 60.0 * np.abs(np.sin(x / 14.0))
        + 9.0 * np.sin(x / 3.1 + y / 4.3)
        + 7.0 * np.cos(y / 2.7 - x / 6.1)
        + 0.013 * x + 0.007 * y
    )
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32632)
    gt = (500000.0, cell_size, 0.0, 4800000.0, 0.0, -cell_size)
    return RasterData(array=dem, geotransform=gt, projection=srs.ExportToWkt(), nodata=-9999.0)


class TestWatershedPort(unittest.TestCase):
    """Native port of GRASS r.watershed (A* search, SFD/MFD accumulation, half-basins)."""

    def setUp(self):
        self.dem_data = make_rough_dem()
        self.valid = np.ones(self.dem_data.shape, dtype=bool)
        self.valid[:6, :9] = False          # a nodata corner
        self.dem = np.where(self.valid, self.dem_data.array, np.nan)

    def _grid(self, mfd):
        return prepare_watershed_grid(
            self.dem, self.valid, self.dem_data.cell_size_x, self.dem_data.cell_size_y, mfd=mfd
        )

    def test_accumulation_and_half_basins(self):
        for mfd in (False, True):
            grid = self._grid(mfd)
            acc = grid.accumulation
            self.assertTrue(np.all(acc[self.valid] >= 1.0 - 1e-9))
            self.assertTrue(np.all(acc[~self.valid] == 0.0))
            self.assertGreater(acc.max(), 200.0)
            # every cell drains somewhere: direction code 1..8, negative on outlets
            drn = grid.drainage
            self.assertTrue(np.all(np.abs(drn[self.valid]) >= 1))
            self.assertTrue(np.all(np.abs(drn[self.valid]) <= 8))

            hb = watershed_half_basins(grid, 150)
            self.assertEqual(hb.shape, self.dem.shape)
            self.assertTrue(np.all(hb[~self.valid] == 0))
            self.assertGreater(np.count_nonzero(hb), 0.7 * self.valid.sum())
            ids = np.unique(hb[hb > 0])
            self.assertGreaterEqual(ids.size, 4)
            # a lower threshold gives more basins
            self.assertGreater(np.unique(watershed_half_basins(grid, 40)).size, ids.size)

    def test_mfd_spreads_flow(self):
        # With multiple flow directions fewer cells keep the minimum accumulation of 1
        acc_sfd = self._grid(False).accumulation
        acc_mfd = self._grid(True).accumulation
        ones_sfd = np.count_nonzero(np.isclose(acc_sfd[self.valid], 1.0))
        ones_mfd = np.count_nonzero(np.isclose(acc_mfd[self.valid], 1.0))
        self.assertLessEqual(ones_mfd, ones_sfd)
        self.assertFalse(np.allclose(acc_sfd, acc_mfd))

    def test_flat_areas_are_drained(self):
        # Terraced DEM with a lake: every flat cell must still get a drainage direction
        dem = np.round(self.dem_data.array / 10.0) * 10.0
        dem[30:50, 20:60] = np.minimum(dem[30:50, 20:60], 560.0)
        dem = np.where(self.valid, dem, np.nan)
        for flats in (True, False):
            grid = prepare_watershed_grid(
                dem, self.valid, 10.0, 10.0, mfd=True, beautify_flats=flats
            )
            drn = grid.drainage
            self.assertTrue(np.all(np.abs(drn[self.valid]) >= 1))
            self.assertAlmostEqual(
                float(grid.accumulation[self.valid].min()), 1.0, places=6
            )
            hb = watershed_half_basins(grid, 150)
            self.assertGreater(np.count_nonzero(hb), 0)
            self.assertTrue(np.all(hb[~self.valid] == 0))

    @unittest.skipUnless(find_grass_command(), "GRASS GIS is not installed")
    def test_identical_to_grass_r_watershed(self):
        self._compare_with_grass(self.dem_data.array)

    @unittest.skipUnless(find_grass_command(), "GRASS GIS is not installed")
    def test_identical_to_grass_on_flat_areas(self):
        # elevation in 5 m steps plus a lake: exercises the flat-area beautification (-b)
        dem = np.round(self.dem_data.array / 5.0) * 5.0
        dem[30:50, 20:60] = np.minimum(dem[30:50, 20:60], 560.0)
        self._compare_with_grass(dem)

    def _compare_with_grass(self, dem_array):
        thresholds = [400, 150, 60]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            dem_path = os.path.join(tmpdir, "dem.tif")
            write_raster(
                dem_path,
                np.where(self.valid, dem_array, -9999.0),
                self.dem_data,
                nodata=-9999.0,
                gdal_dtype=gdal.GDT_Float32,
            )
            dem32 = read_raster(dem_path).array      # what GRASS reads (float32)
            for mfd in (True, False):
                grid = prepare_watershed_grid(
                    dem32, self.valid, self.dem_data.cell_size_x, self.dem_data.cell_size_y, mfd=mfd
                )
                grass = GrassHalfBasinProvider(
                    dem_path, self.dem.shape, thresholds, sfd=not mfd, batch=len(thresholds)
                )
                try:
                    for t in thresholds:
                        np.testing.assert_array_equal(watershed_half_basins(grid, t), grass(t))
                finally:
                    grass.close()


def make_valley_dem(rows: int = 60, cols: int = 41, ridge: bool = False):
    """V-shaped valley along the central column draining south (or an inverted V: a ridge)."""
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    side = np.abs(x - cols // 2) * 2.0
    dem = 500.0 + (rows - y) * 1.0 + (-side if ridge else side)
    dem += 0.01 * np.sin(x * 1.7 + y * 0.9)  # break ties
    return dem


class TestHydrologicalCleaning(unittest.TestCase):
    """Cleaning that never merges across ridges or rivers."""

    def _drainage(self, dem):
        valid = np.ones(dem.shape, dtype=bool)
        return prepare_watershed_grid(dem, valid, 10.0, 10.0, mfd=True).drainage

    @staticmethod
    def _halves(shape, top=0):
        rows, cols = shape
        lab = np.zeros(shape, dtype=np.int32)
        lab[top:, : cols // 2] = 1
        lab[top:, cols // 2 :] = 2
        if top:
            lab[:top, :] = 3
        return lab

    def test_border_classes(self):
        from SUQ.suq_core.cleaning import classify_borders, BORDER_RIDGE, BORDER_VALLEY, BORDER_SLOPE

        lab = self._halves((60, 41), top=20)
        valley = classify_borders(lab, self._drainage(make_valley_dem()))
        self.assertEqual(valley[(1, 2)][0], BORDER_VALLEY)
        self.assertEqual(valley[(1, 3)][0], BORDER_SLOPE)   # upper unit drains into lower one
        ridge = classify_borders(lab, self._drainage(make_valley_dem(ridge=True)))
        self.assertEqual(ridge[(1, 2)][0], BORDER_RIDGE)

    def test_head_of_catchment_halves_are_merged(self):
        dem = make_valley_dem()
        lab = self._halves(dem.shape)
        half = 1260 * 100.0  # each half is 60 x 20-21 cells of 100 m2
        out, rep = clean_slope_units(
            lab, 100.0, 1.5 * half, method="hydrological",
            drainage=self._drainage(dem), return_report=True,
        )
        self.assertEqual(int(out.max()), 1)
        self.assertEqual(rep.n_kept_small, 0)

    def test_never_across_a_ridge(self):
        dem = make_valley_dem(ridge=True)
        lab = self._halves(dem.shape)
        out, rep = clean_slope_units(
            lab, 100.0, 1.5 * 1260 * 100.0, method="hydrological",
            drainage=self._drainage(dem), return_report=True,
        )
        self.assertEqual(int(out.max()), 2)
        self.assertEqual(rep.n_kept_small, 2)
        # the non-hydrological methods do merge them
        self.assertEqual(int(clean_slope_units(lab, 100.0, 1.5 * 1260 * 100.0, method="quick").max()), 1)

    def test_never_across_a_river(self):
        # the two banks of the lower valley receive the water of the upper unit 3
        dem = make_valley_dem()
        lab = self._halves(dem.shape, top=20)
        out = clean_slope_units(
            lab, 100.0, 500 * 100.0, method="hydrological", drainage=self._drainage(dem)
        )
        a, b, c = out[40, 5], out[40, 35], out[5, 20]
        # the banks may only end up together if the whole valley (a closed catchment) is one unit
        self.assertTrue(a != b or a == c)

    def test_small_units_merge_one_at_a_time(self):
        # a chain of small units must not be glued into one block
        lab = np.zeros((10, 40), dtype=np.int32)
        lab[:, :10] = 1          # big
        lab[:, 10:13] = 2        # small
        lab[:, 13:16] = 3        # small
        lab[:, 16:] = 4          # big
        out = clean_slope_units(lab, 1.0, 50.0, method="quick")
        self.assertEqual(int(out.max()), 2)
        self.assertEqual(out[0, 11], out[0, 0])
        self.assertEqual(out[0, 14], out[0, 39])


class TestPlainsAndWaterBodies(unittest.TestCase):
    """Plains (-1) and water bodies (-2) in the outputs, islands merged into them."""

    def test_water_bodies(self):
        from SUQ.suq_core.terrain import detect_water_bodies

        y, x = np.mgrid[0:60, 0:60].astype(np.float64)
        dem = 500.0 + 0.8 * x + 0.5 * y + 0.03 * np.sin(x * 1.3 + y)
        dem[20:40, 15:45] = 510.0                     # flat lake surface, 600 cells
        valid = np.ones(dem.shape, dtype=bool)
        water = detect_water_bodies(dem, 100.0, 5000.0, 0.01, valid)
        self.assertTrue(np.all(water[21:39, 16:44]))
        self.assertLess(water.sum(), 700)
        self.assertFalse(np.any(water[:10, :]))

    def test_plains_edge_slope(self):
        # valley: flat floor (~1°), gentle sides (~6°), steep slopes (~25°), 10 m cells
        x = np.abs(np.arange(80) - 40.0)
        prof = np.where(x <= 8, x * 0.17, np.where(x <= 16, 1.4 + (x - 8) * 1.05, 9.8 + (x - 16) * 4.7))
        dem = np.tile(prof, (60, 1)) + np.arange(60)[:, None] * 0.1
        valid = np.ones(dem.shape, dtype=bool)
        sl = compute_slope_aspect(dem, 10.0, 10.0, valid)[0]
        core = detect_alluvial_plains(sl, 100.0, 5.0, 10000.0, valid)
        wide = detect_alluvial_plains(sl, 100.0, 5.0, 10000.0, valid, edge_slope_deg=8.0)
        self.assertTrue(core[30, 40] and wide[30, 40])
        self.assertFalse(core[30, 40 + 12])
        self.assertTrue(wide[30, 40 + 12])
        self.assertFalse(wide[30, 40 + 30])

    def test_islands_merged_and_classes(self):
        from SUQ.suq_core.cleaning import absorb_enclosed_units, assign_classes

        lab = np.zeros((20, 20), dtype=np.int32)
        lab[:, :8] = 1
        lab[:, 12:] = 3
        plains = np.zeros(lab.shape, dtype=bool)
        plains[:, 8:12] = True
        plains[5:15, 4:8] = True          # plain reaching into unit 1 ...
        lab[plains] = 0
        lab[9:11, 9:11] = 2               # ... and a small unit inside the plain
        plains[9:11, 9:11] = False
        valid = np.ones(lab.shape, dtype=bool)
        out_lab, absorbed = absorb_enclosed_units(lab, plains, min_cells=10)
        self.assertTrue(np.all(absorbed[9:11, 9:11]))
        self.assertEqual(int(absorbed.sum()), 4)
        out = assign_classes(out_lab, valid, plains, None, absorbed)
        self.assertTrue(np.all(out[9:11, 9:11] == -1))
        self.assertTrue(np.all(out[plains] == -1))
        self.assertEqual(sorted(np.unique(out[out > 0]).tolist()), [1, 2])   # renumbered

    def test_hilltop_plains_dropped(self):
        from SUQ.suq_core.terrain import filter_plains_by_position

        y, x = np.mgrid[0:100, 0:100]
        dem = np.abs(x - 50) * 2.0 + 100.0          # V-shaped valley along x = 50
        dem = np.maximum(dem, 0)
        dem[10:20, 5:15] = dem[10:20, 5:15].max()     # flat terrace high on the side
        plains = np.zeros(dem.shape, dtype=bool)
        plains[:, 48:53] = True                     # valley floor
        plains[10:20, 5:15] = True                  # high flat patch
        out = filter_plains_by_position(plains, dem, 1.0, 0.3, 40.0)
        self.assertTrue(np.all(out[:, 48:53]))
        self.assertFalse(np.any(out[10:20, 5:15]))
        self.assertTrue(np.array_equal(filter_plains_by_position(plains, dem, 1.0, 1.0, 40.0), plains))

    def test_plains_inside_water_become_water(self):
        from SUQ.suq_core.cleaning import assign_classes

        lab = np.zeros((20, 20), dtype=np.int32)
        lab[:, :6] = 1
        water = np.zeros(lab.shape, dtype=bool)
        water[2:18, 8:18] = True
        plains = np.zeros(lab.shape, dtype=bool)
        plains[9:11, 12:14] = True        # plain island inside the lake -> water
        plains[:, 6:8] = True             # shore plain next to unit 1 -> stays plain
        water[plains] = False
        out = assign_classes(lab, np.ones(lab.shape, dtype=bool), plains, water)
        self.assertTrue(np.all(out[9:11, 12:14] == -2))
        self.assertTrue(np.all(out[:, 6:8] == -1))

    def test_classes_in_vector_clean_and_metrics(self):
        dem_data = make_synthetic_dem(40, 40, 25.0)
        lab = np.zeros((40, 40), dtype=np.int32)
        lab[:, :18] = 1
        lab[:, 22:] = 2
        lab[:20, :18] = 3
        lab[:, 18:22] = -1
        lab[0:2, 0:2] = 4                                  # tiny unit to clean
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            gpkg = os.path.join(tmpdir, "c.gpkg")
            polygonize_labels(lab, dem_data, gpkg)
            ds = ogr.Open(gpkg)
            classes = {f.GetField("su_id"): f.GetField("class") for f in ds.GetLayer(0)}
            ds = None
        self.assertEqual(classes[-1], "Alluvial plain")
        self.assertEqual(classes[1], "Slope unit")
        cleaned = clean_slope_units(lab, 625.0, 10000.0, method="quick")
        self.assertTrue(np.all(cleaned[lab == -1] == 0))     # left out of the cleaning
        _, _, _, _, s, c, *_ = compute_slope_aspect(dem_data.array, 25.0, 25.0)
        m1 = compute_segmentation_metrics(lab, s, c, 625.0)
        m0 = compute_segmentation_metrics(np.where(lab > 0, lab, 0), s, c, 625.0)
        self.assertAlmostEqual(m1.v_fin, m0.v_fin)
        self.assertAlmostEqual(m1.i_fin, m0.i_fin)


def rect(x0, y0, x1, y1):
    return ogr.CreateGeometryFromWkt(
        f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"
    )


def write_polygons(path, projection, features, field="name"):
    """Vector of (wkt or geometry, value) polygons."""
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    layer = ds.CreateLayer("p", srs=srs, geom_type=ogr.wkbUnknown)
    layer.CreateField(ogr.FieldDefn(field, ogr.OFTString))
    for geom, value in features:
        f = ogr.Feature(layer.GetLayerDefn())
        if value is not None:
            f.SetField(0, value)
        f.SetGeometry(geom)
        layer.CreateFeature(f)
    layer = None
    ds = None


def read_features(path):
    ds = ogr.Open(path)
    out = [(f.GetGeometryRef().Clone(), f.items()) for f in ds.GetLayer(0)]
    ds = None
    return out


def coverage_errors(geoms):
    """(largest overlap between two polygons, area of the union, sum of areas)."""
    from SUQ.suq_core.predefined import _EnvelopeIndex, as_multipolygon, polygon_area

    index = _EnvelopeIndex(geoms)
    worst = 0.0
    for i, g in enumerate(geoms):
        for j in index.near(g):
            if j > i:
                worst = max(worst, polygon_area(g.Intersection(geoms[j])))
    return worst, as_multipolygon(geoms).UnionCascaded().GetArea(), sum(g.GetArea() for g in geoms)


class TestPredefinedUnits(unittest.TestCase):
    """Predefined polygons laid over the slope units."""

    def setUp(self):
        # 40 x 40 cells of 10 m, origin (0, 400)
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32632)
        self.ref = RasterData(np.zeros((40, 40)), (0.0, 10.0, 0.0, 400.0, 0.0, -10.0),
                              srs.ExportToWkt(), None)
        self.valid = np.ones((40, 40), dtype=bool)
        self.lab = np.ones((40, 40), dtype=np.int32)
        self.lab[:, 20:] = 2

    def build(self, *geoms):
        from SUQ.suq_core.predefined import build_predefined

        return build_predefined([(i, g, {"name": f"p{i}"}) for i, g in enumerate(geoms)],
                                self.ref, self.valid)

    def test_thin_diagonal_road_separates_the_units(self):
        from SUQ.suq_core.predefined import overlay_predefined, stamp_predefined, exact_polygons

        # 3 m wide, on 10 m cells, crossing the whole grid obliquely
        road = ogr.CreateGeometryFromWkt("LINESTRING(-20 83, 420 291)").Buffer(1.5)
        pre = self.build(road)
        out = overlay_predefined(self.lab, pre.mask)
        self.assertEqual(int(out.max()), 4)                      # 2 units cut in 2 each
        stamped = stamp_predefined(out, pre)
        polys, strips = exact_polygons(stamped, self.ref, pre)
        self.assertEqual(strips, 0)
        self.assertEqual(sorted(p[0] for p in polys), [1, 2, 3, 4])
        dem_box = rect(0, 0, 400, 400)
        inside = [g for _, g in polys] + [pre.units[0].geometry.Intersection(dem_box)]
        worst, union, total = coverage_errors(inside)
        self.assertLess(worst, 1e-6)
        self.assertAlmostEqual(union, 160000.0, places=4)
        self.assertAlmostEqual(total, 160000.0, places=4)
        for _, g in polys:
            self.assertEqual(g.GetGeometryName(), "POLYGON")
            self.assertTrue(g.IsValid())
        # the road itself is not changed, even outside the DEM
        self.assertTrue(pre.units[0].geometry.Equals(road))

    def test_small_piece_is_cleaned_but_never_across_the_road(self):
        from SUQ.suq_core.predefined import overlay_predefined

        # the road leaves a narrow strip of unit 1 next to unit 2
        road = rect(170, 0, 180, 400)
        pre = self.build(road)
        out = overlay_predefined(self.lab, pre.mask)
        self.assertEqual(int(out.max()), 3)
        cleaned = clean_slope_units(out, 100.0, 120 * 100.0, method="quick")
        self.assertEqual(int(cleaned.max()), 2)
        self.assertEqual(cleaned[5, 19], cleaned[5, 30])         # joined to unit 2
        self.assertNotEqual(cleaned[5, 19], cleaned[5, 5])       # not across the road
        self.assertTrue(np.all(cleaned[pre.mask] == 0))

    def test_enclosed_piece_is_kept(self):
        from SUQ.suq_core.predefined import overlay_predefined

        ring = rect(100, 100, 180, 180).Difference(rect(120, 120, 160, 160))
        pre = self.build(ring)
        out = overlay_predefined(self.lab, pre.mask)
        cleaned, rep = clean_slope_units(out, 100.0, 5000.0, method="quick", return_report=True)
        self.assertEqual(rep.n_kept_small, 1)
        self.assertGreater(int(cleaned[26, 14]), 0)

    def test_multipart_overlap_and_outside(self):
        multi = ogr.CreateGeometryFromWkt(
            "MULTIPOLYGON(((10 10,50 10,50 50,10 50,10 10)),((100 100,150 100,150 150,100 150,100 100)))"
        )
        pre = self.build(multi, rect(30, 30, 90, 90), rect(9000, 9000, 9100, 9100))
        self.assertEqual([u.code for u in pre.units], [-1001, -1002, -1003])
        self.assertEqual([u.source_id for u in pre.units], [0, 0, 1])
        self.assertEqual(pre.n_outside, 1)
        self.assertEqual(pre.n_overlaps, 1)
        self.assertAlmostEqual(pre.units[2].geometry.GetArea(), 3600.0 - 400.0)

    def test_predefined_cells_do_not_count_in_the_statistics(self):
        dem = make_valley_dem()
        valid = np.ones(dem.shape, dtype=bool)
        _, _, s, c, nx, ny, nz = compute_slope_aspect(dem, 10.0, 10.0, valid_mask=valid)
        grid = prepare_watershed_grid(dem, valid, 10.0, 10.0, mfd=True)
        pre = np.zeros(dem.shape, dtype=bool)
        pre[18:42, 3:17] = True                                  # a terrace on one slope
        ang = np.random.default_rng(1).uniform(0, 2 * np.pi, dem.shape)
        # the same terrain, with an aspect full of noise inside the predefined unit
        s2, c2 = np.where(pre, np.sin(ang), s), np.where(pre, np.cos(ang), c)
        calls = []

        def half_basins(thc):
            calls.append(thc)
            return watershed_half_basins(grid, thc)

        def run(s, c, mask, **kw):
            return create_slope_units(
                None, s, c, nx, ny, nz, 100.0, 40000.0, 1000.0, 0.1, valid_mask=valid,
                half_basin_provider=half_basins, predefined_mask=mask, **kw)

        clean, noisy = run(s, c, pre), run(s2, c2, pre)
        self.assertTrue(np.array_equal(clean.labels, noisy.labels))
        self.assertTrue(np.array_equal(clean.cv_map, noisy.cv_map))
        self.assertTrue(np.array_equal(clean.area_map, noisy.area_map))
        # without the mask the noise does divide the slope
        self.assertGreater(run(s2, c2, None).n_units, run(s, c, None).n_units)
        # no unit inside, every other cell has one, and every unit is contiguous
        self.assertTrue(np.array_equal(clean.labels > 0, ~pre))
        for i in range(1, clean.n_units + 1):
            part = clean.labels == i
            self.assertEqual(clump_labels(part.astype(np.int32), part)[1], 1)

        opts = [
            optimize_slope_units(
                None, a, b, nx, ny, nz, 100.0, 40000.0, cvmin_range=(0.05, 0.3),
                areamin_range=(1000.0, 5000.0), cleansize=1000.0, valid_mask=valid,
                half_basin_provider=half_basins, predefined_mask=pre)
            for a, b in ((s, c), (s2, c2))
        ]
        self.assertEqual(opts[0].best_f, opts[1].best_f)
        self.assertTrue(np.array_equal(opts[0].best_cleaned_labels, opts[1].best_cleaned_labels))
        self.assertTrue(np.all(opts[0].best_cleaned_labels[pre] == 0))

    def test_flow_crosses_predefined_cells_in_the_hydrological_cleaning(self):
        # catchments are measured through the road: water from upstream is not hidden
        dem = make_valley_dem()
        valid = np.ones(dem.shape, dtype=bool)
        drainage = prepare_watershed_grid(dem, valid, 10.0, 10.0, mfd=True).drainage
        for top, joined in ((20, True), (40, False)):     # 65% and 32% of the catchment
            lab = np.zeros(dem.shape, dtype=np.int32)
            lab[:top] = 3
            lab[top + 1 :, :20] = 1
            lab[top + 1 :, 20:] = 2
            out = clean_slope_units(
                lab, 100.0, 900 * 100.0, method="hydrological", drainage=drainage,
                flow_mask=(lab == 0),
            )
            self.assertEqual(out[50, 5] == out[50, 35], joined)
            self.assertEqual(int(out[10, 5] == out[50, 5]), 0)


class TestSplit(unittest.TestCase):
    """Division of slope units by polygons."""

    def split(self, features, unit=None, min_area=0.0):
        from SUQ.suq_core.split import Splitter

        unit = unit if unit is not None else rect(0, 0, 100, 100)
        pieces = Splitter([(g, (v,)) for g, v in features]).split(unit, min_area)
        self.assertAlmostEqual(sum(p.area for p in pieces), unit.GetArea(), places=4)
        worst, _, _ = coverage_errors([p.geometry for p in pieces])
        self.assertLess(worst, 1e-6)
        return [(round(p.area, 3), p.joined(1)[0]) for p in pieces]

    def test_no_intersection_keeps_the_unit(self):
        self.assertEqual(self.split([(rect(200, 200, 300, 300), "A")]), [(10000.0, None)])

    def test_partial_cover_and_whole_cover(self):
        self.assertEqual(self.split([(rect(-10, -10, 40, 110), "A")]), [(6000.0, None), (4000.0, "A")])
        self.assertEqual(self.split([(rect(-10, -10, 400, 110), "A")]), [(10000.0, "A")])

    def test_small_piece_joins_its_neighbour(self):
        feats = [(rect(0, 0, 60, 100), "A"), (rect(60, 0, 99, 100), "B"), (rect(99, 0, 100, 100), "C")]
        self.assertEqual(self.split(feats, min_area=500.0), [(6000.0, "A"), (4000.0, "B, C")])
        self.assertEqual(len(self.split(feats, min_area=50.0)), 3)

    def test_unit_smaller_than_the_minimum_joins_all_values(self):
        feats = [(rect(0, 0, 30, 100), "A"), (rect(30, 0, 100, 100), "B")]
        self.assertEqual(self.split(feats, min_area=20000.0), [(10000.0, "B, A")])

    def test_disconnected_patches_are_separate(self):
        feats = [(rect(0, 0, 100, 30), "A"), (rect(0, 70, 100, 100), "A"), (rect(0, 30, 100, 70), "B")]
        self.assertEqual(self.split(feats, min_area=100.0), [(4000.0, "B"), (3000.0, "A"), (3000.0, "A")])

    def test_same_value_has_no_border_and_overlaps_join(self):
        feats = [(rect(0, 0, 50, 100), "A"), (rect(50, 0, 100, 100), "A")]
        self.assertEqual(self.split(feats), [(10000.0, "A")])
        feats = [(rect(0, 0, 60, 100), "A"), (rect(40, 0, 100, 100), "B")]
        self.assertEqual(self.split(feats), [(4000.0, "A"), (4000.0, "B"), (2000.0, "A, B")])

    def test_without_fields_every_polygon_divides(self):
        from SUQ.suq_core.split import Splitter

        s = Splitter([(rect(0, 0, 50, 100), ()), (rect(50, 0, 100, 100), ())])
        self.assertEqual(len(s.split(rect(0, 0, 100, 100), 10.0)), 2)

    def test_digitizing_noise_is_ignored(self):
        feats = [(rect(0, 0, 50.001, 100), "A"), (rect(50, 0, 100, 100), "B")]
        self.assertEqual([v for _, v in self.split(feats)], ["A", "B"])

    def test_random_polygons_cover_the_unit_exactly(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            feats = []
            for k in range(8):
                c = rng.uniform(0, 100, 2)
                r = rng.uniform(10, 60)
                a = np.sort(rng.uniform(0, 2 * np.pi, 9))
                pts = [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in a]
                pts.append(pts[0])
                wkt = "POLYGON((" + ",".join(f"{x} {y}" for x, y in pts) + "))"
                feats.append((ogr.CreateGeometryFromWkt(wkt), f"v{k % 4}"))
            out = self.split(feats, min_area=300.0)
            self.assertTrue(len(out) == 1 or min(a for a, _ in out) >= 300.0)


class TestQGISProviderIntegration(unittest.TestCase):
    """Verify SUQPlugin & all 6 Processing algorithms load and run inside QGIS."""

    def test_qgis_processing_provider(self):
        from qgis.core import QgsApplication, QgsProcessingFeedback
        from SUQ.suq_plugin import SUQPlugin

        qgs = QgsApplication([], False)
        qgs.initQgis()
        try:
            self._run_provider_checks()
        finally:
            qgs.exitQgis()
            # exitQgis() unregisters the GDAL drivers; restore them for the other tests
            gdal.AllRegister()
            ogr.RegisterAll()

    def _run_provider_checks(self):
        from qgis.core import QgsApplication, QgsProcessingFeedback
        from SUQ.suq_plugin import SUQPlugin

        if True:
            plugin = SUQPlugin()
            plugin.initProcessing()

            registry = QgsApplication.processingRegistry()
            provider = registry.providerById("suq")
            self.assertIsNotNone(provider)
            alg_ids = {alg.id() for alg in provider.algorithms()}
            self.assertEqual(
                alg_ids,
                {"suq:create", "suq:clean", "suq:metrics", "suq:optimize", "suq:nested", "suq:split"},
            )

            # Execute suq:create end-to-end via Processing
            dem_data = make_synthetic_dem(60, 60, 25.0)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                dem_path = os.path.join(tmpdir, "dem.tif")
                out_tif = os.path.join(tmpdir, "out_su.tif")
                out_gpkg = os.path.join(tmpdir, "out_su.gpkg")
                write_raster(dem_path, dem_data.array, dem_data, nodata=-9999.0, gdal_dtype=gdal.GDT_Float32)

                alg = registry.algorithmById("suq:create")
                feedback = QgsProcessingFeedback()
                from qgis.core import QgsProcessingContext

                context = QgsProcessingContext()
                params = {
                    "DEM": dem_path,
                    "THRESH": 300000.0,
                    "AREAMIN": 20000.0,
                    "CVMIN": 0.25,
                    "RF": 2,
                    "MAXITERATION": 12,
                    "OUTPUT_RASTER": out_tif,
                    "OUTPUT_VECTOR": out_gpkg,
                }
                res, ok = alg.run(params, context, feedback)
                self.assertTrue(ok)
                self.assertTrue(os.path.exists(out_tif))
                self.assertTrue(os.path.exists(out_gpkg))

                # the three tools with a cleaning step default to Quick
                for alg_id, pname in (("suq:clean", "METHOD"), ("suq:optimize", "CLEAN_METHOD"),
                                      ("suq:nested", "CLEAN_METHOD")):
                    pdef = registry.algorithmById(alg_id).parameterDefinition(pname)
                    self.assertIsNotNone(pdef, (alg_id, pname))
                    self.assertEqual(pdef.options()[int(pdef.defaultValue())], "Quick (longest shared border)")

                # suq:create with automatic plains and water bodies: classes -1 / -2
                lake_dem = dem_data.array.copy()
                lake_dem[25:35, 25:35] = float(np.nanmin(lake_dem[25:35, 25:35]))
                lake_path = os.path.join(tmpdir, "lake.tif")
                write_raster(lake_path, lake_dem, dem_data, nodata=-9999.0, gdal_dtype=gdal.GDT_Float32)
                cls_tif = os.path.join(tmpdir, "cls.tif")
                cls_gpkg = os.path.join(tmpdir, "cls.gpkg")
                res, ok = registry.algorithmById("suq:create").run(
                    dict(params, DEM=lake_path, WATER_BODIES=True, WATER_TOLERANCE=0.0,
                         WATER_MIN_AREA=20000.0, OUTPUT_RASTER=cls_tif, OUTPUT_VECTOR=cls_gpkg),
                    QgsProcessingContext(), QgsProcessingFeedback(),
                )
                self.assertTrue(ok)
                cls = read_raster(cls_tif, dtype=np.int32).array
                self.assertGreater(int(np.count_nonzero(cls == -2)), 90)
                ds = ogr.Open(cls_gpkg)
                names = {f.GetField("class") for f in ds.GetLayer(0)}
                ds = None
                self.assertIn("Water body", names)

                # suq:clean keeps the water body as it is
                cls_clean = os.path.join(tmpdir, "cls_clean.tif")
                res, ok = registry.algorithmById("suq:clean").run(
                    {"INPUT_SU": cls_tif, "DEM": lake_path, "CLEANSIZE": 60000.0,
                     "OUTPUT_RASTER": cls_clean},
                    QgsProcessingContext(), QgsProcessingFeedback(),
                )
                self.assertTrue(ok)
                np.testing.assert_array_equal(
                    read_raster(cls_clean, dtype=np.int32).array == -2, cls == -2
                )

                # suq:clean, hydrological method, on the units just created
                clean_tif = os.path.join(tmpdir, "clean.tif")
                clean_gpkg = os.path.join(tmpdir, "clean.gpkg")
                alg = registry.algorithmById("suq:clean")
                res, ok = alg.run(
                    {
                        "INPUT_SU": out_tif,
                        "DEM": dem_path,
                        "CLEANSIZE": 60000.0,
                        "METHOD": 0,
                        "OUTPUT_RASTER": clean_tif,
                        "OUTPUT_VECTOR": clean_gpkg,
                    },
                    QgsProcessingContext(),
                    QgsProcessingFeedback(),
                )
                self.assertTrue(ok)

                # suq:nested with hydrological cleaning of every layer
                nest_dir = os.path.join(tmpdir, "nested")
                res, ok = registry.algorithmById("suq:nested").run(
                    {
                        "DEM": dem_path,
                        "THRESH": 300000.0,
                        "AREAMIN": 20000.0,
                        "CVMIN_LEVELS": "0.2, 0.4",
                        "CLEANSIZE": 40000.0,
                        "CLEAN_METHOD": 0,
                        "OUTPUT_DIR": nest_dir,
                    },
                    QgsProcessingContext(),
                    QgsProcessingFeedback(),
                )
                self.assertTrue(ok)
                self.assertTrue(any(f.endswith(".gpkg") for f in os.listdir(nest_dir)))

                # suq:optimize: best pair marked in the CSV, or a text file when no CSV
                opt = registry.algorithmById("suq:optimize")
                common = {
                    "DEM": dem_path, "THRESH": 300000.0, "CLEANSIZE": 20000.0,
                    "CVMIN_MIN": 0.1, "CVMIN_MAX": 0.3, "AREAMIN_MIN": 20000.0,
                    "AREAMIN_MAX": 40000.0, "EPSILON_CV": 0.2, "EPSILON_AREA": 20000.0,
                }
                csv_path = os.path.join(tmpdir, "cand.csv")
                res, ok = opt.run(
                    dict(common, OUTPUT_RASTER=os.path.join(tmpdir, "opt1.tif"), OUTPUT_CSV=csv_path),
                    QgsProcessingContext(), QgsProcessingFeedback(),
                )
                self.assertTrue(ok)
                import csv as _csv
                with open(csv_path, encoding="utf-8") as fh:
                    rows = list(_csv.DictReader(fh))
                self.assertEqual(rows[0]["best"], "1")
                self.assertEqual(sum(r["best"] == "1" for r in rows), 1)
                self.assertAlmostEqual(float(rows[0]["cvmin"]), res["BEST_CVMIN"])
                self.assertAlmostEqual(float(rows[0]["areamin"]), res["BEST_AREAMIN"])

                res, ok = opt.run(
                    dict(common, OUTPUT_RASTER=os.path.join(tmpdir, "opt2.tif")),
                    QgsProcessingContext(), QgsProcessingFeedback(),
                )
                self.assertTrue(ok)
                txt = os.path.join(tmpdir, "opt2_best_parameters.txt")
                self.assertTrue(os.path.exists(txt))
                with open(txt, encoding="utf-8") as fh:
                    content = fh.read()
                self.assertIn(f"cvmin   = {res['BEST_CVMIN']}", content)
                self._check_predefined_and_split(registry, params, dem_path, dem_data, tmpdir)

                ds = ogr.Open(clean_gpkg)
                lyr = ds.GetLayer(0)
                names = [lyr.GetLayerDefn().GetFieldDefn(i).GetName() for i in range(lyr.GetLayerDefn().GetFieldCount())]
                self.assertIn("small_kept", names)
                self.assertIn("area_m2", names)
                n_feat = lyr.GetFeatureCount()
                lyr = None
                ds = None
                self.assertGreater(n_feat, 0)

            plugin.unload()

    def _check_predefined_and_split(self, registry, params, dem_path, dem_data, tmpdir):
        from qgis.core import QgsProcessingContext, QgsProcessingFeedback

        def run(alg_id, p):
            res, ok = registry.algorithmById(alg_id).run(
                p, QgsProcessingContext(), QgsProcessingFeedback())
            self.assertTrue(ok, alg_id)
            return res

        x0, y0 = 500000.0, 4800000.0
        road = ogr.CreateGeometryFromWkt(
            f"LINESTRING({x0 + 100} {y0 - 400},{x0 + 1400} {y0 - 900})").Buffer(5.0)
        lake = rect(x0 + 900, y0 - 600, x0 + 1200, y0 - 300)
        pre_path = os.path.join(tmpdir, "pre.gpkg")
        write_polygons(pre_path, dem_data.projection, [(road, "road"), (lake, "lake")])
        path = lambda name: os.path.join(tmpdir, name)  # noqa: E731

        def check(tif, gpkg):
            lab = read_raster(tif, dtype=np.int32).array
            codes = np.unique(lab[lab < -1000])
            self.assertTrue(set(codes.tolist()) <= {-1001, -1002} and codes.size == 2)
            feats = read_features(gpkg)
            names = {it["su_id"]: it["name"] for _, it in feats if it["class"] == "Predefined unit"}
            self.assertEqual(names, {-1001: "road", -1002: "lake"})
            exact = {it["su_id"]: g for g, it in feats if it["class"] == "Predefined unit"}
            self.assertAlmostEqual(exact[-1001].SymDifference(road).GetArea(), 0.0, places=4)
            worst, union, total = coverage_errors([g for g, _ in feats])
            self.assertLess(worst, 1e-5)
            self.assertAlmostEqual(union, 60 * 60 * 625.0, places=2)
            ids = [it["su_id"] for _, it in feats if it["su_id"] > 0]
            self.assertEqual(len(ids), len(set(ids)))            # never multipart
            # units of the raster are contiguous
            _, n = clump_labels(lab.astype(np.int64), lab > 0)
            self.assertEqual(n, int(lab.max()))
            return lab

        run("suq:create", dict(params, PREDEFINED=pre_path, OUTPUT_RASTER=path("pc.tif"),
                               OUTPUT_VECTOR=path("pc.gpkg"), OUTPUT_AREA_MAP=path("pa.tif"),
                               OUTPUT_CV_MAP=path("pv.tif")))
        created = check(path("pc.tif"), path("pc.gpkg"))
        area = read_raster(path("pa.tif")).array
        self.assertAlmostEqual(float(area[created == 1][0]), np.count_nonzero(created == 1) * 625.0)
        self.assertTrue(np.all(area[created < 0] == 0))
        for method in (0, 2):
            run("suq:clean", {"INPUT_SU": path("pc.tif"), "DEM": dem_path, "CLEANSIZE": 60000.0,
                              "METHOD": method, "PREDEFINED": pre_path,
                              "OUTPUT_RASTER": path(f"pk{method}.tif"),
                              "OUTPUT_VECTOR": path(f"pk{method}.gpkg")})
            cleaned = check(path(f"pk{method}.tif"), path(f"pk{method}.gpkg"))
            np.testing.assert_array_equal(cleaned < -1000, created < -1000)
        # without the layer the codes are kept; over a plain raster the layer is laid first
        run("suq:clean", {"INPUT_SU": path("pc.tif"), "DEM": dem_path, "CLEANSIZE": 60000.0,
                          "METHOD": 2, "OUTPUT_RASTER": path("pn.tif")})
        np.testing.assert_array_equal(read_raster(path("pn.tif"), dtype=np.int32).array, cleaned)
        run("suq:clean", {"INPUT_SU": params["OUTPUT_RASTER"], "DEM": dem_path, "CLEANSIZE": 60000.0,
                          "METHOD": 2, "PREDEFINED": pre_path, "OUTPUT_RASTER": path("pl.tif"),
                          "OUTPUT_VECTOR": path("pl.gpkg")})
        np.testing.assert_array_equal(check(path("pl.tif"), path("pl.gpkg")), cleaned)
        # a different predefined layer is refused
        other = path("other.gpkg")
        write_polygons(other, dem_data.projection, [(lake, "lake")])
        from qgis.core import QgsProcessingException
        with self.assertRaises(QgsProcessingException):
            registry.algorithmById("suq:clean").run(
                {"INPUT_SU": path("pc.tif"), "DEM": dem_path, "PREDEFINED": other,
                 "OUTPUT_RASTER": path("px.tif")},
                QgsProcessingContext(), QgsProcessingFeedback(), catchExceptions=False)

        run("suq:nested", {"DEM": dem_path, "THRESH": 300000.0, "AREAMIN": 20000.0,
                           "CVMIN_LEVELS": "0.2, 0.4", "CLEANSIZE": 40000.0, "CLEAN_METHOD": 2,
                           "PREDEFINED": pre_path, "OUTPUT_DIR": path("pnest")})
        for f in sorted(os.listdir(path("pnest"))):
            if f.endswith(".tif"):
                check(os.path.join(path("pnest"), f), os.path.join(path("pnest"), f[:-4] + ".gpkg"))
        run("suq:optimize", {"DEM": dem_path, "THRESH": 300000.0, "CLEANSIZE": 20000.0,
                             "CVMIN_MIN": 0.1, "CVMIN_MAX": 0.3, "AREAMIN_MIN": 20000.0,
                             "AREAMIN_MAX": 40000.0, "EPSILON_CV": 0.2, "EPSILON_AREA": 20000.0,
                             "PREDEFINED": pre_path, "OUTPUT_RASTER": path("po.tif"),
                             "OUTPUT_VECTOR": path("po.gpkg")})
        check(path("po.tif"), path("po.gpkg"))

        # suq:split on the cleaned units
        litho = path("litho.gpkg")
        write_polygons(litho, dem_data.projection, [
            (rect(x0 - 50, y0 - 1600, x0 + 487.3, y0 + 50), "granite"),
            (rect(x0 + 487.3, y0 - 1000.7, x0 + 1600, y0 + 50), "schist"),
        ], field="class")                                        # name clash with the SU field
        before = read_features(path("pk2.gpkg"))
        res = run("suq:split", {"INPUT_SU": path("pk2.gpkg"), "SPLIT": litho, "FIELDS": ["class"],
                                "MINSIZE": 10000.0, "DEM": dem_path,
                                "OUTPUT_VECTOR": path("sp.gpkg"), "OUTPUT_RASTER": path("sp.tif")})
        after = read_features(path("sp.gpkg"))
        self.assertGreater(res["N_SPLIT"], 0)
        for su in {it["su_id"] for _, it in before}:
            a0 = sum(g.GetArea() for g, it in before if it["su_id"] == su)
            a1 = sum(g.GetArea() for g, it in after if it["su_id"] == su)
            self.assertAlmostEqual(a0, a1, places=2)             # nothing lost or joined
        for g, it in after:
            if it["su_id"] < 0:
                self.assertIsNone(it["class_2"])
        sid = [it["split_id"] for _, it in after if it["su_id"] > 0]
        self.assertEqual(sorted(sid), list(range(1, len(sid) + 1)))
        parts = {}
        for _, it in after:
            if it["su_id"] > 0:
                parts.setdefault(it["su_id"], []).append(it["part"])
        for g, it in after:
            if it["su_id"] > 0 and len(parts[it["su_id"]]) > 1:
                self.assertGreaterEqual(g.GetArea(), 10000.0)
        self.assertTrue(any(len(p) > 1 for p in parts.values()))
        worst, union, _ = coverage_errors([g for g, _ in after])
        self.assertLess(worst, 1e-5)
        self.assertAlmostEqual(union, 60 * 60 * 625.0, places=2)
        values = {it["class_2"] for _, it in after}
        self.assertTrue({"granite", "schist", None} <= values, values)
        lab = read_raster(path("sp.tif"), dtype=np.int32).array
        np.testing.assert_array_equal(lab < -1000, created < -1000)
        self.assertTrue(set(sid) >= set(np.unique(lab[lab > 0]).tolist()))


if __name__ == "__main__":
    unittest.main()
