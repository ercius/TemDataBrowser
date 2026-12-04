"""Tests for the calibrated line measurement plugin (MeasurePlugIn)."""

from __future__ import annotations

import math
import os
import time

import numpy as np
from qtpy import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from TemDataBrowser import create_app
from TemDataBrowser.measure_plugin import compute_line_measurement, format_distance


def _wait_until(predicate, timeout_s: float = 5.0):
    qapp = QtWidgets.QApplication.instance()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if qapp is not None:
            qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_format_distance_matches_axis_units():
    # Direct SI fallback (no Angstrom dual label)
    assert format_distance(0.0, "m") == "0.000 nm"
    assert format_distance(5e-12, "m") == "5.00 pm"
    assert format_distance(2.5e-10, "m") == "250.00 pm"
    assert format_distance(25e-9, "m") == "25.000 nm"
    assert format_distance(1.5e-6, "m") == "1.500 µm"
    assert format_distance(2.25e-3, "m") == "2.250 mm"

    # Explicit X/Y axis prefix overrides fallback so label matches axis verbatim
    assert format_distance(2.5e-10, "m", axis_prefix="n", axis_scale=1e9) == "0.250 nm"
    assert format_distance(500e-9, "m", axis_prefix="µ", axis_scale=1e6) == "0.500 µm"

    # Uncalibrated & custom units
    assert format_distance(42.5, "pixels") == "42.50 pixels"
    assert format_distance(42.5, "") == "42.50 pixels"
    assert format_distance(3.25, "1/nm") == "3.25 1/nm"


def test_compute_line_measurement_geometry():
    m = compute_line_measurement(
        (1.0e-9, 2.0e-9),
        (4.0e-9, 6.0e-9),
        "m",
        axis_prefix="n",
        axis_scale=1e9,
    )
    assert math.isclose(m["distance"], 5.0e-9, rel_tol=1e-9)
    assert math.isclose(m["dx"], 3.0e-9, rel_tol=1e-9)
    assert math.isclose(m["dy"], 4.0e-9, rel_tol=1e-9)
    assert math.isclose(m["angle_deg"], math.degrees(math.atan2(4.0, 3.0)), rel_tol=1e-9)
    assert m["label"] == "5.000 nm"
    assert "Å" not in m["label"]


def test_measure_plugin_calibrated_emd_and_toggle(tmp_path):
    from ncempy.io import emd

    emd_path = tmp_path / "cal_image.emd"
    ny, nx = 128, 128
    dx_nm = 0.1  # 0.1 nm/px -> total width 12.8 nm
    img = np.random.default_rng(0).random((ny, nx), dtype=np.float32)
    dims = (
        (np.arange(ny, dtype=np.float32) * dx_nm, "Y", "nm"),
        (np.arange(nx, dtype=np.float32) * dx_nm, "X", "nm"),
    )
    with emd.fileEMD(str(emd_path), readonly=False) as f:
        f.put_emdgroup("HAADF", img, dims, overwrite=True)

    qsettings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app(argv=[str(tmp_path)], qsettings=qsettings)
    try:
        plugin = app.plugins["measure_line"]
        assert plugin.show_button.text() == "Measure"

        app.settings["data_filename"] = str(emd_path)
        tem_view = app.views["TEM data viewer"]
        _wait_until(lambda: tem_view.data is not None and tem_view.data.shape == (ny, nx))

        # Toggle Measure ON
        plugin.show_button.setChecked(True)
        QtWidgets.QApplication.processEvents()

        assert plugin._roi is not None
        assert plugin._label is not None
        assert plugin.last_measurement is not None
        # Default line spans 40% of 12.8 nm = 5.120 nm
        expected_m = 0.4 * nx * dx_nm * 1e-9
        assert math.isclose(plugin.last_measurement["distance"], expected_m, rel_tol=1e-4)
        assert plugin._label.toPlainText() == "5.120 nm"
        assert "Å" not in plugin._label.toPlainText()

        # Move endpoints to a 3 nm x 4 nm diagonal -> 5.000 nm
        plugin.set_endpoints((2.0e-9, 2.0e-9), (5.0e-9, 6.0e-9))
        QtWidgets.QApplication.processEvents()
        assert math.isclose(plugin.last_measurement["distance"], 5.0e-9, rel_tol=1e-6)
        assert plugin._label.toPlainText() == "5.000 nm"
        assert "5.000 nm" in app.ui.statusbar.currentMessage()

        # Switching to non-image view (TemMetadataView) detaches cleanly
        app.settings["view_name"] = "TEM metadata viewer"
        QtWidgets.QApplication.processEvents()
        assert plugin._roi is None
        assert plugin._label is None

        # Switching back to TEM data viewer re-attaches cleanly
        app.settings["view_name"] = "TEM data viewer"
        QtWidgets.QApplication.processEvents()
        assert plugin._roi is not None
        assert plugin._label is not None

        # Toggle Measure OFF
        plugin.show_button.setChecked(False)
        QtWidgets.QApplication.processEvents()
        assert plugin._roi is None
        assert plugin._label is None
    finally:
        app.views["TEM data viewer"]._loader.close()
        app.ui.close()


def test_measure_plugin_switching_files_preserves_image_framing(tmp_path):
    """Switching from a large-FOV file to a small-FOV file must frame the new image."""
    from ncempy.io import emd

    ny, nx = 100, 100
    large_path = tmp_path / "large_fov.emd"
    small_path = tmp_path / "small_fov.emd"

    # Large FOV: 5.0 nm/px -> 500 nm wide
    with emd.fileEMD(str(large_path), readonly=False) as f:
        dims = (
            (np.arange(ny, dtype=np.float32) * 5.0, "Y", "nm"),
            (np.arange(nx, dtype=np.float32) * 5.0, "X", "nm"),
        )
        f.put_emdgroup("HAADF", np.ones((ny, nx), dtype=np.float32), dims, overwrite=True)

    # Small FOV: 0.05 nm/px -> 5 nm wide (100x smaller)
    with emd.fileEMD(str(small_path), readonly=False) as f:
        dims = (
            (np.arange(ny, dtype=np.float32) * 0.05, "Y", "nm"),
            (np.arange(nx, dtype=np.float32) * 0.05, "X", "nm"),
        )
        f.put_emdgroup("HAADF", np.full((ny, nx), 2.0, dtype=np.float32), dims, overwrite=True)

    qsettings = QtCore.QSettings(str(tmp_path / "s3.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app(argv=[str(tmp_path)], qsettings=qsettings)
    try:
        plugin = app.plugins["measure_line"]
        tem_view = app.views["TEM data viewer"]

        app.settings["data_filename"] = str(large_path)
        _wait_until(lambda: tem_view.data is not None and float(tem_view.data[0, 0]) == 1.0)

        plugin.show_button.setChecked(True)
        QtWidgets.QApplication.processEvents()
        assert math.isclose(plugin.last_measurement["distance"], 200e-9, rel_tol=1e-3)

        # Switch to the 100x smaller FOV image
        app.settings["data_filename"] = str(small_path)
        _wait_until(lambda: tem_view.data is not None and float(tem_view.data[0, 0]) == 2.0)
        _wait_until(
            lambda: plugin.last_measurement is not None
            and math.isclose(plugin.last_measurement["distance"], 2.0e-9, rel_tol=1e-2)
        )

        # Verify ViewBox actually frames the 5 nm image rather than staying zoomed at 500 nm
        x_range = tem_view.plt.getViewBox().viewRange()[0]
        x_span = abs(x_range[1] - x_range[0])
        assert x_span < 20e-9, f"ViewBox stayed zoomed out: x_range={x_range}"
        assert plugin._label.toPlainText() == "2.000 nm"
    finally:
        app.views["TEM data viewer"]._loader.close()
        app.ui.close()


def test_measure_plugin_uncalibrated_pixels(tmp_path):
    from imageio.v3 import imwrite

    png_path = tmp_path / "plain.png"
    arr = np.zeros((100, 200), dtype=np.uint8)
    arr[20:80, 40:160] = 200
    imwrite(png_path, arr)

    qsettings = QtCore.QSettings(str(tmp_path / "s2.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app(argv=[str(tmp_path)], qsettings=qsettings)
    try:
        plugin = app.plugins["measure_line"]
        app.settings["data_filename"] = str(png_path)
        _wait_until(
            lambda: getattr(app.current_view, "imview", None) is not None
            and app.current_view.imview.getImageItem().image is not None
        )

        plugin.show_button.setChecked(True)
        QtWidgets.QApplication.processEvents()

        assert plugin._roi is not None
        assert plugin.last_measurement is not None
        assert plugin.last_measurement["unit"] == "pixels"
        # Default line spans 40% of 200 px = 80.00 pixels
        assert math.isclose(plugin.last_measurement["distance"], 80.0, rel_tol=1e-4)
        assert plugin._label.toPlainText() == "80.00 pixels"
    finally:
        app.views["TEM data viewer"]._loader.close()
        app.ui.close()


def test_diffraction_reciprocal_calibration_and_measure(tmp_path):
    """Diffraction images with '1/nm' units keep calibrated reciprocal axes and measurement."""
    from ncempy.io import emd

    emd_path = tmp_path / "diff_pattern.emd"
    ny, nx = 100, 100
    dk = 0.02  # 0.02 1/nm per pixel -> total span 2.0 1/nm
    img = np.ones((ny, nx), dtype=np.float32)
    dims = (
        (np.arange(ny, dtype=np.float32) * dk, "ky", "1/nm"),
        (np.arange(nx, dtype=np.float32) * dk, "kx", "1/nm"),
    )
    with emd.fileEMD(str(emd_path), readonly=False) as f:
        f.put_emdgroup("diffraction", img, dims, overwrite=True)

    qsettings = QtCore.QSettings(str(tmp_path / "s4.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app(argv=[str(tmp_path)], qsettings=qsettings)
    try:
        plugin = app.plugins["measure_line"]
        tem_view = app.views["TEM data viewer"]

        app.settings["data_filename"] = str(emd_path)
        _wait_until(lambda: tem_view.data is not None and tem_view.data.shape == (ny, nx))

        assert tem_view.pixel_unit == "1/nm"
        assert tem_view.plt.getAxis("bottom").labelUnits == "1/nm"
        assert tem_view.plt.getAxis("bottom").autoSIPrefix is False

        plugin.show_button.setChecked(True)
        QtWidgets.QApplication.processEvents()
        # Default line spans 40% of 2.0 1/nm = 0.8 1/nm
        assert math.isclose(plugin.last_measurement["distance"], 0.8, rel_tol=1e-4)
        assert plugin._label.toPlainText() == "0.8 1/nm"
    finally:
        app.views["TEM data viewer"]._loader.close()
        app.ui.close()
