"""Headless Qt + MCP tests for TemDataBrowser's general Dataset selector."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path

import ncempy.io.emd
import ncempy.io.mrc
import numpy as np
from fastmcp.client import Client
from qtpy import QtCore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from TemDataBrowser import TemView, create_app, list_tem_datasets


def _wait_until(qtapp, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qtapp.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _cleanup_app(app):
    if getattr(app, "mcp_plugin", None) is not None:
        app.mcp_plugin.stop_server()
    for view in app.views.values():
        if hasattr(view, "_loader"):
            view._loader.close()
    if hasattr(app, "_stop_file_refresh"):
        app._stop_file_refresh()
    app.tree_view.setModel(None)
    app.fs_model.deleteLater()
    app.ui.close()
    app.ui.deleteLater()
    app.qtapp.processEvents()


def _make_multi_emd(path: Path) -> Path:
    y0, x0 = np.mgrid[0:64, 0:64]
    arr0 = np.cos(2.0 * np.pi * x0 / 8.0).astype(np.float32)  # X fringes
    y1, x1 = np.mgrid[0:48, 0:80]
    arr1 = np.cos(2.0 * np.pi * y1 / 8.0).astype(np.float32)  # Y fringes

    dims0 = ncempy.io.emd.defaultDims(arr0, pixel_size=(0.1, 0.1), pixel_unit=("nm", "nm"))
    dims1 = ncempy.io.emd.defaultDims(arr1, pixel_size=(0.2, 0.2), pixel_unit=("nm", "nm"))
    with ncempy.io.emd.fileEMD(path, readonly=False) as f:
        f.put_emdgroup("ch0_HAADF", arr0, dims0)
        f.put_emdgroup("ch1_BF", arr1, dims1)
    return path


def test_single_dataset_mrc_keeps_selector_visible(tmp_path):
    mrc_path = tmp_path / "single.mrc"
    ncempy.io.mrc.mrcWriter(str(mrc_path), np.ones((2, 16, 20), dtype=np.float32), (0.2, 0.2, 0.2))

    qsettings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app([str(mrc_path)], qsettings=qsettings)
    try:
        view = app.views[TemView.name]
        assert _wait_until(app.qtapp, lambda: view.data is not None)
        assert not view.dataset_combo.isHidden()
        assert view.dataset_combo.count() == 1
        assert not view.dataset_combo.isEnabled()
        assert view.dataset_count_label.text() == "1 / 1"
    finally:
        _cleanup_app(app)


def test_multi_dataset_emd_selector_and_fft_sync(tmp_path):
    emd_path = _make_multi_emd(tmp_path / "multi_channels.emd")

    dsets = list_tem_datasets(emd_path)
    assert len(dsets) == 2
    assert dsets[0]["name"] == "ch0_HAADF"
    assert dsets[1]["name"] == "ch1_BF"

    qsettings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app([str(emd_path)], qsettings=qsettings)
    try:
        view = app.views[TemView.name]
        fft_plugin = app.plugins["live_fft"]

        assert _wait_until(app.qtapp, lambda: view.data is not None and view.data.shape == (64, 64))
        assert view.dataset_combo.isEnabled()
        assert view.dataset_combo.count() == 2
        assert view.dataset_count_label.text() == "1 / 2"
        assert "HAADF" in view.dataset_combo.itemText(0)
        assert "BF" in view.dataset_combo.itemText(1)

        # Open Live FFT and verify it tracks dataset switching
        fft_plugin.show_button.setChecked(True)
        assert _wait_until(
            app.qtapp, lambda: fft_plugin.fft_data is not None and fft_plugin.fft_data.shape == (64, 64)
        )

        # Switch to dataset 1 via the QComboBox
        view.dataset_combo.setCurrentIndex(1)
        assert _wait_until(app.qtapp, lambda: view.data is not None and view.data.shape == (48, 80))
        assert view.dataset_index == 1
        assert view.dataset_count_label.text() == "2 / 2"
        assert _wait_until(
            app.qtapp, lambda: fft_plugin.fft_data is not None and fft_plugin.fft_data.shape == (48, 80)
        )
    finally:
        _cleanup_app(app)


def test_mcp_load_image_with_dataset_index(tmp_path):
    emd_path = _make_multi_emd(tmp_path / "mcp_multi.emd")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    qsettings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app(
        ["--mcp", "--mcp-host", "127.0.0.1", "--mcp-port", str(port), str(tmp_path)],
        qsettings=qsettings,
    )
    try:
        # Wait for MCP server port
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            app.qtapp.processEvents()
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.05)

        holder = {}
        done = threading.Event()

        async def _call():
            async with Client(f"http://127.0.0.1:{port}/mcp") as client:
                r1 = await client.call_tool(
                    "load_image", {"file_path": str(emd_path), "dataset_index": 1}
                )
                return r1.structured_content or json.loads(r1.content[0].text)

        def _runner():
            try:
                holder["res"] = asyncio.run(_call())
            except BaseException as exc:
                holder["err"] = exc
            finally:
                done.set()

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        while not done.is_set():
            app.qtapp.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
            time.sleep(0.01)
        t.join(timeout=5.0)
        if "err" in holder:
            raise holder["err"]

        res = holder["res"]
        assert res["success"] is True
        assert res["dataset_index"] == 1
        assert res["shape"] == [48, 80]
        assert len(res["datasets"]) == 2
        assert res["datasets"][1]["name"] == "ch1_BF"
    finally:
        _cleanup_app(app)


def test_focal_series_xy_focus_axis_reordering(tmp_path):
    """3D (X, Y, Focus) EMD stacks should be reordered to (Focus, X, Y) with X/Y pixel scale."""
    emd_path = tmp_path / "focal_series.emd"
    arr = np.arange(32 * 32 * 5, dtype=np.uint16).reshape(32, 32, 5)
    dims = [
        [np.arange(32, dtype=np.float64) * 0.05, "X", "[n_m]"],
        [np.arange(32, dtype=np.float64) * 0.05, "Y", "[n_m]"],
        [np.arange(5, dtype=np.float64) * 5.0, "Focus", "[n_m]"],
    ]
    with ncempy.io.emd.fileEMD(emd_path, readonly=False) as f:
        f.put_emdgroup("STEM focal series", arr, dims)

    qsettings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    app = create_app([str(emd_path)], qsettings=qsettings)
    try:
        view = app.views[TemView.name]
        assert _wait_until(app.qtapp, lambda: view.data is not None)
        assert view.data.shape == (5, 32, 32)
        assert view.pixel_unit == "nm"
        assert np.allclose(view.pixel_size, (0.05, 0.05))
    finally:
        _cleanup_app(app)
