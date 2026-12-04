from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("TemDataBrowser")
except PackageNotFoundError:
    __version__ = "0.0.0"

import argparse
import functools
import inspect
import json
import re
import sys
import threading

from ScopeFoundry import BaseApp
from ScopeFoundry.helper_funcs import load_qt_ui_from_pkg
from ScopeFoundry.data_browser import DataBrowser, DataBrowserView
from qtpy import QtCore, QtWidgets, QtGui
import pyqtgraph as pg
import numpy as np

import imageio.v3 as iio
import ncempy

# Use row-major instead of col-major
pg.setConfigOption('imageAxisOrder', 'row-major')

# Every line of the FEI tomography-parameter log is prefixed with a fixed-width
# "MM/DD/YY HH:MM:SS " timestamp; what follows it is indented to show which section a
# parameter belongs to.
_TIMESTAMP_RE = re.compile(r'^\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2} ')
_VALUE_KEY = '_value'

# Mapping from raw pixelUnit strings to (scale_to_axis_unit, axis_unit, reported_unit, enable_si_prefix)
_SPATIAL_UNIT_SCALES = {
    'm': (1.0, 'm', 'm', True),
    'mm': (1e-3, 'm', 'mm', True),
    'um': (1e-6, 'm', 'um', True),
    'µm': (1e-6, 'm', 'um', True),
    'μm': (1e-6, 'm', 'um', True),
    '[u_m]': (1e-6, 'm', 'um', True),
    'u_m': (1e-6, 'm', 'um', True),
    'nm': (1e-9, 'm', 'nm', True),
    '[n_m]': (1e-9, 'm', 'nm', True),
    'n_m': (1e-9, 'm', 'nm', True),
    'A': (1e-10, 'm', 'A', True),
    'Ang': (1e-10, 'm', 'A', True),
    'Å': (1e-10, 'm', 'A', True),
    'pm': (1e-12, 'm', 'pm', True),
    # Reciprocal-space (diffraction) and angular units
    '1/nm': (1.0, '1/nm', '1/nm', False),
    'nm^-1': (1.0, '1/nm', '1/nm', False),
    '1/n_m': (1.0, '1/nm', '1/nm', False),
    '[n_m^-1]': (1.0, '1/nm', '1/nm', False),
    '[1/n_m]': (1.0, '1/nm', '1/nm', False),
    '1/m': (1e-9, '1/nm', '1/nm', False),
    'm^-1': (1e-9, '1/nm', '1/nm', False),
    '1/um': (1.0, '1/µm', '1/µm', False),
    '1/µm': (1.0, '1/µm', '1/µm', False),
    '1/μm': (1.0, '1/µm', '1/µm', False),
    'um^-1': (1.0, '1/µm', '1/µm', False),
    'µm^-1': (1.0, '1/µm', '1/µm', False),
    '1/A': (1.0, '1/Å', '1/Å', False),
    '1/Å': (1.0, '1/Å', '1/Å', False),
    '1/Ang': (1.0, '1/Å', '1/Å', False),
    'A^-1': (1.0, '1/Å', '1/Å', False),
    'Å^-1': (1.0, '1/Å', '1/Å', False),
    'mrad': (1.0, 'mrad', 'mrad', False),
    'rad': (1.0, 'rad', 'rad', True),
    'deg': (1.0, 'deg', 'deg', False),
    '°': (1.0, 'deg', 'deg', False),
    'eV': (1.0, 'eV', 'eV', True),
}


def _apply_image_calibration(imview, plt, pixel_size=None, pixel_unit=None, allow_custom_unit=False):
    """Apply pixel scale transform and axis labels to a PyQtGraph ImageView + PlotItem.

    Returns ((xscale, yscale), reported_unit) in matching units.
    """
    if pixel_size is None:
        xscale = yscale = 1.0
    elif isinstance(pixel_size, (tuple, list, np.ndarray)):
        if len(pixel_size) == 1:
            xscale = yscale = float(pixel_size[0])
        elif len(pixel_size) >= 2:
            xscale = float(pixel_size[0])
            yscale = float(pixel_size[1])
        else:
            xscale = yscale = 1.0
    else:
        xscale = yscale = float(pixel_size)

    unit_str = str(pixel_unit).strip() if pixel_unit is not None else ''
    if unit_str in _SPATIAL_UNIT_SCALES:
        unit_scale, axis_unit, reported_unit, enable_si_prefix = _SPATIAL_UNIT_SCALES[unit_str]
    elif allow_custom_unit and unit_str:
        unit_scale = 1.0
        axis_unit = unit_str
        reported_unit = unit_str
        enable_si_prefix = False
    else:
        unit_scale = 1.0
        xscale = 1.0
        yscale = 1.0
        axis_unit = 'pixels'
        reported_unit = 'pixels'
        enable_si_prefix = False

    img = imview.getImageItem()
    tr = QtGui.QTransform()
    img.setTransform(tr.scale(xscale * unit_scale, yscale * unit_scale))

    p1_bottom = plt.getAxis('bottom')
    p1_bottom.enableAutoSIPrefix(enable_si_prefix)
    p1_bottom.setLabel('X', units=axis_unit)
    p1_left = plt.getAxis('left')
    p1_left.enableAutoSIPrefix(enable_si_prefix)
    p1_left.setLabel('Y', units=axis_unit)

    plt.autoRange()
    return (xscale, yscale), reported_unit


def _parse_fei_value(raw):
    raw = raw.strip()
    if raw == '':
        return None
    if raw in ('Yes', 'ON'):
        return True
    if raw in ('No', 'OFF'):
        return False
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_fei_parameters(lines):
    """Parse the vendor tomography-parameter log into a nested dict.

    Section headers (e.g. "STEM imaging mode", "Check Focus") repeat parameter names
    like "Periodicity (high tilt range)" under different settings, so a flat dict would
    have later sections silently overwrite earlier ones. Indentation depth tells sections
    apart from their children, so it is used to nest rather than flatten them.

    A line can be a leaf, a header with no value of its own ("STEM imaging mode"), or
    both at once ("Check Focus: Yes" has its own value and also has Periodicity settings
    indented beneath it) -- every line is therefore pushed as a potential parent, and
    _collapse resolves what it actually turned out to be once all its children are known.
    """
    root = {}
    stack = [(-1, root)]
    for raw_line in lines:
        line = _TIMESTAMP_RE.sub('', raw_line)
        stripped = line.strip()
        if not stripped:
            continue

        # The stack must unwind to this line's depth before deciding whether to skip it,
        # or a skipped section header (e.g. a "-----" rule right after a depth-1 line)
        # would leave a stale frame on the stack and misparent everything that follows.
        depth = len(line) - len(line.lstrip(' '))
        while stack[-1][0] >= depth:
            stack.pop()

        if set(stripped) == {'-'}:
            continue  # decorative rule; never has children of its own
        parent = stack[-1][1]

        if ':' in stripped:
            key, _, value = stripped.partition(':')
            key, value = key.strip(), _parse_fei_value(value)
        else:
            key, value = stripped, None

        node = {_VALUE_KEY: value}
        parent[key] = node
        stack.append((depth, node))

    _collapse(root)
    return root


def _collapse(node):
    """Resolve each {_value, ...children} node into its final shape.

    No children and no value -> True (a bare flag like "STEM imaging mode" turned out
    to introduce no sub-parameters). No children, a value -> that value. Children and no
    value -> a dict of just the children. Both -> a dict of the children plus 'value'.
    """
    for key, child in node.items():
        value = child.pop(_VALUE_KEY)
        _collapse(child)
        if not child:
            node[key] = value if value is not None else True
        elif value is not None:
            child['value'] = value
            node[key] = child
        else:
            node[key] = child


class _AsyncFileLoader(QtCore.QObject):
    """Runs blocking file reads on a background thread and delivers results on the GUI thread.

    A monotonic generation token cancels stale loads when the user switches files quickly
    so only the most recently requested file updates the view.
    """

    _loaded = QtCore.Signal(int, str, object, object)  # gen, fname, result, error

    def __init__(self, on_success, on_error, parent=None):
        super().__init__(parent)
        self._on_success = on_success
        self._on_error = on_error
        self._gen = 0
        self._closed = False
        self._loaded.connect(self._deliver, QtCore.Qt.ConnectionType.QueuedConnection)

    def cancel_pending(self):
        self._gen += 1

    def close(self):
        self._closed = True
        self._gen += 1

    def load(self, fname, reader_func):
        self._gen += 1
        gen = self._gen
        fname_str = str(fname)

        def _worker():
            try:
                result = reader_func(fname_str)
                err = None
            except Exception as exc:
                result = None
                err = exc
            if not self._closed and gen == self._gen:
                self._loaded.emit(gen, fname_str, result, err)

        threading.Thread(target=_worker, daemon=True).start()
        return gen

    @QtCore.Slot(int, str, object, object)
    def _deliver(self, gen, fname, result, error):
        if self._closed or gen != self._gen:
            return
        if error is not None:
            self._on_error(fname, error)
        else:
            self._on_success(fname, result)


def _ncempy_read_supports_dataset_num():
    try:
        return 'dataset_num' in inspect.signature(ncempy.read).parameters
    except (TypeError, ValueError):
        return False


def list_tem_datasets(fname):
    """List available datasets in a TEM file without reading full pixel arrays.

    Uses ``ncempy.io.list_datasets`` when available and falls back cleanly on
    older ``ncempy`` releases.
    """
    if hasattr(ncempy.io, 'list_datasets'):
        return ncempy.io.list_datasets(fname)

    path = Path(fname)
    suffix = path.suffix.lower()
    if suffix in ('.dm3', '.dm4'):
        datasets = []
        with ncempy.io.dm.fileDM(path, on_memory=False) as f:
            start = 1 if f.numObjects > 1 else 0
            for idx, ii in enumerate(range(start, f.numObjects)):
                sh0 = (int(f.zSize2[ii]), int(f.zSize[ii]), int(f.ySize[ii]), int(f.xSize[ii]))
                shape = tuple(s for s in sh0 if s > 1) or (int(f.ySize[ii]), int(f.xSize[ii]))
                tag_name = f.allTags.get(f'.ImageList.{ii + 1}.Name')
                name = str(tag_name) if tag_name else f'Dataset {idx}'
                datasets.append({'index': idx, 'name': name, 'shape': shape, 'dtype': None, 'format': 'dm'})
        return datasets
    if suffix in ('.emd', '.h5', '.hdf5'):
        try:
            datasets = []
            with ncempy.io.emd.fileEMD(path, readonly=True) as f:
                for idx, group in enumerate(f.list_emds):
                    dset = group['data']
                    datasets.append({
                        'index': idx,
                        'name': group.name.split('/')[-1] or f'Dataset {idx}',
                        'shape': tuple(int(s) for s in dset.shape),
                        'dtype': str(dset.dtype),
                        'format': 'emd',
                    })
            return datasets
        except ncempy.io.emd.NoEmdDataSets:
            if suffix == '.emd':
                datasets = []
                with ncempy.io.emdVelox.fileEMDVelox(path) as f:
                    for idx, group in enumerate(f.list_data):
                        try:
                            name = f.parseMetaData(group).get('detectorName') or group.name.split('/')[-1]
                        except Exception:
                            name = group.name.split('/')[-1] or f'Dataset {idx}'
                        dset = group['Data']
                        raw_shape = tuple(int(s) for s in dset.shape)
                        shape = tuple(s for s in raw_shape if s > 1) or raw_shape
                        datasets.append({
                            'index': idx,
                            'name': str(name),
                            'shape': shape,
                            'dtype': str(dset.dtype),
                            'format': 'emdVelox',
                        })
                return datasets
    return [{'index': 0, 'name': path.name, 'shape': None, 'dtype': None, 'format': suffix.lstrip('.')}]


def _format_dataset_label(entry):
    idx = entry.get('index', 0)
    name = entry.get('name') or f'Dataset {idx}'
    shape = entry.get('shape')
    if shape:
        shape_str = '×'.join(str(s) for s in shape)
        return f'{idx}: {name} ({shape_str})'
    return f'{idx}: {name}'


def _read_tem_file(fname, dataset_num=0):
    """Read and normalize a TEM file dataset in a background thread (no Qt calls)."""
    is_stemtomo = False
    suffix = Path(fname).suffix.lower()
    if suffix == '.emd':
        # Check for special STEMTomo7 Berkeley EMD files
        try:
            with ncempy.io.emd.fileEMD(fname) as f0:
                if 'data' in f0.file_hdl:
                    if 'stemtomo version' in f0.file_hdl['data'].attrs:
                        is_stemtomo = True
        except ncempy.io.emd.NoEmdDataSets:
            # Velox files throw this error, they are not Berkeley EMD files
            is_stemtomo = False

    try:
        datasets = list_tem_datasets(fname)
    except Exception:
        datasets = [{'index': 0, 'name': Path(fname).name, 'shape': None, 'dtype': None, 'format': suffix.lstrip('.')}]

    if _ncempy_read_supports_dataset_num():
        file = ncempy.read(fname, dataset_num=dataset_num)
    elif suffix in ('.dm3', '.dm4'):
        file = ncempy.io.dm.dmReader(fname, dSetNum=dataset_num)
    else:
        file = ncempy.read(fname, dsetNum=dataset_num)

    # Remove singular dimensions (tracking surviving axes for pixelSize/pixelUnit/pixelName)
    raw_data = np.asarray(file['data'])
    raw_shape = raw_data.shape
    kept_axes = [i for i, s in enumerate(raw_shape) if s != 1]
    data = np.squeeze(raw_data)

    pixel_sizes = list(file.get('pixelSize', []))
    pixel_units = list(file.get('pixelUnit', []))
    pixel_names = list(file.get('pixelName', []))

    if len(pixel_sizes) == len(raw_shape) and len(kept_axes) == data.ndim:
        pixel_sizes = [pixel_sizes[i] for i in kept_axes]
    if len(pixel_units) == len(raw_shape) and len(kept_axes) == data.ndim:
        pixel_units = [pixel_units[i] for i in kept_axes]
    if len(pixel_names) == len(raw_shape) and len(kept_axes) == data.ndim:
        pixel_names = [pixel_names[i] for i in kept_axes]

    # Test for > 3D data and reduce if possible
    if data.ndim == 4 and is_stemtomo:
        print('Warning: only showing 1 image per tilt angle for STEMTomo7 data.')
        data = data[:, 0, :, :]
        if len(pixel_sizes) == 4:
            pixel_sizes = [pixel_sizes[0], pixel_sizes[2], pixel_sizes[3]]
        if len(pixel_units) == 4:
            pixel_units = [pixel_units[0], pixel_units[2], pixel_units[3]]
        if len(pixel_names) == 4:
            pixel_names = [pixel_names[0], pixel_names[2], pixel_names[3]]
    elif data.ndim == 4:
        print(f'Warning: Reducing {data.ndim}-D data to 3-D.')
        data = data[0, :, :, :]
        if len(pixel_sizes) == 4:
            pixel_sizes = pixel_sizes[1:]
        if len(pixel_units) == 4:
            pixel_units = pixel_units[1:]
        if len(pixel_names) == 4:
            pixel_names = pixel_names[1:]
    elif data.ndim > 4:
        print(f'{data.ndim}-D data files are not supported.')

    # Move trailing stack axis (e.g. (X, Y, Focus) or (H, H, N) Velox/Berkeley series)
    # to axis 0 so PyQtGraph ImageView displays (N, Y, X) slices with proper X/Y calibration.
    if data.ndim == 3:
        stack_last = False
        if len(pixel_names) == 3:
            names_lower = [str(n).strip().lower() for n in pixel_names]
            if (
                names_lower[0] in ('x', 'y')
                and names_lower[1] in ('x', 'y')
                and names_lower[2] not in ('x', 'y')
            ):
                stack_last = True
        elif (
            data.shape[0] == data.shape[1]
            and data.shape[2] != data.shape[0]
            and (
                len(pixel_sizes) == 2
                or (
                    len(pixel_sizes) == 3
                    and np.isclose(float(pixel_sizes[0]), float(pixel_sizes[1]))
                    and not np.isclose(float(pixel_sizes[1]), float(pixel_sizes[2]))
                )
            )
        ):
            stack_last = True

        if stack_last:
            data = np.moveaxis(data, 2, 0)
            if len(pixel_sizes) == 3:
                pixel_sizes = [pixel_sizes[2], pixel_sizes[0], pixel_sizes[1]]
            if len(pixel_units) == 3:
                pixel_units = [pixel_units[2], pixel_units[0], pixel_units[1]]

    xscale = float(pixel_sizes[-2]) if len(pixel_sizes) >= 2 else 1.0
    yscale = float(pixel_sizes[-1]) if len(pixel_sizes) >= 1 else 1.0
    pixel_unit = pixel_units[-1] if pixel_units else 'pixels'
    return data, xscale, yscale, pixel_unit, int(dataset_num), datasets


class imageioView(DataBrowserView):
    """ Handles most normal image types like TIF, PNG, etc."""

    # This name is used in the GUI for the DataBrowser
    name = 'Image viewer (imageio)'

    read_file = staticmethod(iio.imread)

    def __init__(self, databrowser):
        super().__init__(databrowser)
        self.data = None
        self._loader = _AsyncFileLoader(
            self._on_load_success,
            self._on_load_error,
            parent=self.q_object,
        )
        if hasattr(self.databrowser, 'qtapp') and self.databrowser.qtapp is not None:
            self.databrowser.qtapp.aboutToQuit.connect(self._loader.close)

    def setup(self):
        # create the GUI and viewer settings, runs once at program start up
        # self.ui should be a QWidget of some sort, here we use a pyqtgraph ImageView
        self.ui = self.imview = pg.ImageView()

    def is_file_supported(self, fname):
        # Tells the DataBrowser whether this plug-in would likely be able
        # to read the given file name
        # here we are using the file extension to make a guess
        ext = Path(fname).suffix
        return ext.lower() in ['.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp', '.webp']

    def on_change_data_filename(self, fname):
        # A new file has been selected by the user, load asynchronously and display it
        self.databrowser.ui.statusbar.showMessage(f'Loading {Path(fname).name}...')
        self._loader.load(fname, self.read_file)

    def apply_loaded_data(self, fname, data):
        """Apply already-read image data on the GUI thread (cancels pending async loads)."""
        self._loader.cancel_pending()
        self._on_load_success(fname, data)

    def _on_load_success(self, fname, data):
        self.data = np.asarray(data)
        if self.data.ndim == 3 and self.data.shape[-1] in (3, 4):
            self.imview.setImage(self.data, axes={'y': 0, 'x': 1, 'c': 2})
        elif self.data.ndim == 3:
            self.imview.setImage(self.data, axes={'t': 0, 'y': 1, 'x': 2})
        else:
            self.imview.setImage(self.data)
        self.databrowser.ui.statusbar.showMessage(f'Loaded {Path(fname).name}', 3000)

    def _on_load_error(self, fname, err):
        # When a failure to load occurs, zero out image and show error message
        self.imview.setImage(np.zeros((10, 10)))
        self.databrowser.ui.statusbar.showMessage(
            "failed to load %s:\n%s" % (fname, err)
        )


class TemView(DataBrowserView):
    """ Data browser for common S/TEM file types """

    # This name is used in the GUI for the DataBrowser
    name = 'TEM data viewer'

    read_file = staticmethod(_read_tem_file)

    def __init__(self, databrowser):
        super().__init__(databrowser)
        self.data = None
        self.pixel_size = None
        self.pixel_unit = None
        self.datasets = []
        self.dataset_index = 0
        self._current_fname = None
        self._loader = _AsyncFileLoader(
            self._on_load_success,
            self._on_load_error,
            parent=self.q_object,
        )
        if hasattr(self.databrowser, 'qtapp') and self.databrowser.qtapp is not None:
            self.databrowser.qtapp.aboutToQuit.connect(self._loader.close)

    def setup(self):
        """ create the GUI and viewer settings, runs once at program start up
            self.ui should be a QWidget of some sort, here we use a pyqtgraph ImageView
        """
        self.ui = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.ui)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        self.dataset_label = QtWidgets.QLabel('Dataset:')
        self.dataset_combo = QtWidgets.QComboBox()
        self.dataset_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.MinimumExpanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.dataset_combo.setEnabled(False)
        self.dataset_count_label = QtWidgets.QLabel('0 / 0')
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_combo_changed)
        bar.addWidget(self.dataset_label)
        bar.addWidget(self.dataset_combo, stretch=1)
        bar.addWidget(self.dataset_count_label)
        layout.addLayout(bar)

        self.plt = pg.PlotItem(labels={'bottom': ('X', ''), 'left': ('Y', '')})
        self.imview = pg.ImageView(view=self.plt)
        self.imview.ui.roiBtn.hide()
        self.imview.ui.menuBtn.hide()
        layout.addWidget(self.imview, stretch=1)

    def is_file_supported(self, fname):
        """ Tells the DataBrowser whether this plug-in would likely be able
        to read the given file name. Here we are using the file extension
        to make a guess
        """
        ext = Path(fname).suffix.lower()
        return ext in ['.dm3', '.dm4', '.mrc', '.ali', '.rec', '.emd', '.ser', '.img']

    def on_change_data_filename(self, fname):
        """ A new file has been selected by the user, load asynchronously and display it """
        print(f'Loading {fname}...')
        self._current_fname = str(fname)
        self.databrowser.ui.statusbar.showMessage(f'Loading {Path(fname).name}...')
        self._loader.load(fname, lambda f: self.read_file(f, dataset_num=0))

    def select_dataset(self, dataset_num: int):
        """Load a specific dataset index from the currently open file asynchronously."""
        if not self._current_fname:
            return
        idx = int(dataset_num)
        self.databrowser.ui.statusbar.showMessage(
            f'Loading dataset {idx} of {Path(self._current_fname).name}...'
        )
        self._loader.load(
            self._current_fname,
            lambda f, d=idx: self.read_file(f, dataset_num=d),
        )

    def _on_dataset_combo_changed(self, idx: int):
        if hasattr(self, 'dataset_combo'):
            self.dataset_combo.hidePopup()
        if idx < 0 or not self._current_fname or idx == self.dataset_index:
            return
        self.select_dataset(idx)

    def _update_dataset_selector(self, datasets, active_index: int):
        self.datasets = list(datasets) if datasets else []
        self.dataset_index = int(active_index)
        if not hasattr(self, 'dataset_combo'):
            return
        new_items = [
            (_format_dataset_label(entry), entry.get('index', 0))
            for entry in self.datasets
        ]
        existing_items = [
            (self.dataset_combo.itemText(i), self.dataset_combo.itemData(i))
            for i in range(self.dataset_combo.count())
        ]
        self.dataset_combo.blockSignals(True)
        try:
            if new_items != existing_items:
                self.dataset_combo.hidePopup()
                self.dataset_combo.clear()
                for label, idx in new_items:
                    self.dataset_combo.addItem(label, idx)
            if 0 <= active_index < self.dataset_combo.count():
                self.dataset_combo.setCurrentIndex(active_index)
            self.dataset_combo.setEnabled(len(self.datasets) > 1)
        finally:
            self.dataset_combo.blockSignals(False)
        total = len(self.datasets)
        if total > 0:
            self.dataset_count_label.setText(f'{active_index + 1} / {total}')
        else:
            self.dataset_count_label.setText('0 / 0')

    def apply_loaded_data(self, fname, payload):
        """Apply already-read TEM payload on the GUI thread (cancels pending async loads)."""
        self._loader.cancel_pending()
        self._on_load_success(fname, payload)

    def _on_load_success(self, fname, payload):
        if len(payload) == 6:
            data, xscale, yscale, raw_unit, dataset_num, datasets = payload
        else:
            data, xscale, yscale, raw_unit = payload
            dataset_num = 0
            datasets = [{'index': 0, 'name': Path(fname).name, 'shape': tuple(data.shape), 'dtype': str(data.dtype), 'format': Path(fname).suffix.lstrip('.')}]

        self._current_fname = str(fname)
        self.data = data
        self._update_dataset_selector(datasets, dataset_num)
        self.imview.setImage(self.data)
        self.pixel_size, self.pixel_unit = _apply_image_calibration(
            self.imview,
            self.plt,
            pixel_size=(xscale, yscale),
            pixel_unit=raw_unit,
            allow_custom_unit=False,
        )
        self.databrowser.ui.statusbar.showMessage(f'Loaded {Path(fname).name}', 3000)

    def _on_load_error(self, fname, err):
        # When a failure to load occurs, zero out image and show error message
        self.imview.setImage(np.zeros((10, 10)))
        self.databrowser.ui.statusbar.showMessage(
            f'failed to load {fname}:\n{err}'
        )


class ArrayImageView(DataBrowserView):
    """Viewer for in-memory 2D/3D numpy arrays and decoded images (e.g. from MCP tools)."""

    name = 'In-memory image viewer'

    def __init__(self, databrowser):
        super().__init__(databrowser)
        self.data = None
        self.title = ''
        self.pixel_size = None
        self.pixel_unit = None

    def setup(self):
        self.plt = pg.PlotItem(labels={'bottom': ('X', ''), 'left': ('Y', '')})
        self.ui = self.imview = pg.ImageView(view=self.plt)
        self.imview.ui.roiBtn.hide()
        self.imview.ui.menuBtn.hide()

    def is_file_supported(self, fname):
        # Never hijack normal file clicks in the DataBrowser file tree
        return False

    def set_array(self, data, title='', pixel_size=None, pixel_unit=None):
        """Display a 2D grayscale, 2D RGB/RGBA, or 3D grayscale stack numpy array."""
        arr = np.asarray(data)
        if np.iscomplexobj(arr):
            raise ValueError(
                'Complex arrays cannot be displayed directly; pass magnitude or phase.'
            )

        # Squeeze leading/extra singular dimensions while keeping at least 2D
        if arr.ndim > 3 or (arr.ndim == 3 and arr.shape[-1] not in (3, 4)):
            squeezed = np.squeeze(arr)
            if squeezed.ndim >= 2:
                arr = squeezed

        if arr.ndim not in (2, 3):
            raise ValueError(
                f'Expected a 2D or 3D image array, got shape {arr.shape} ({arr.ndim}D).'
            )

        self.data = arr
        self.title = title or ''

        # Explicitly tell PyQtGraph whether 3D data is color (H, W, 3|4) or stack (N, H, W)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            self.imview.setImage(arr, axes={'y': 0, 'x': 1, 'c': 2})
        elif arr.ndim == 3:
            self.imview.setImage(arr, axes={'t': 0, 'y': 1, 'x': 2})
        else:
            self.imview.setImage(arr, axes={'y': 0, 'x': 1})

        self.pixel_size, self.pixel_unit = _apply_image_calibration(
            self.imview,
            self.plt,
            pixel_size=pixel_size,
            pixel_unit=pixel_unit,
            allow_custom_unit=True,
        )
        self.plt.setTitle(self.title)


class TemMetadataView(DataBrowserView):
    """ A viewer to read meta data from a file and display it as text. """

    name = 'TEM metadata viewer'

    def setup(self):
        self.ui = QtWidgets.QTextEdit("File metadata")

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_dm_metadata(fname, index=0):
        """ Reads important metadata from DM files"""
        with ncempy.io.dm.fileDM(fname) as f:
            meta_data = f.getMetadata(index=index)

        return meta_data

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_mrc_metadata(path):
        """ Reads important metadata from MRC and related files."""
        with ncempy.io.mrc.fileMRC(path) as f:
            meta_data = f.getMetadata()

        # Read tilt angles from .rawtlt file if it exists
        rawtltName = Path(path).with_suffix('.rawtlt')
        if rawtltName.exists():
            with open(rawtltName, 'r') as f1:
                tilts = list(map(float, f1))
            meta_data['tilt angles'] = tilts

        # Read FEI parameters from .txt file if it exists
        FEIparameters = Path(path).with_suffix('.txt')
        if FEIparameters.exists():
            try:
                with open(FEIparameters, 'r', encoding='utf-8-sig') as f2:
                    lines = f2.readlines()
            except UnicodeDecodeError:
                with open(FEIparameters, 'r', encoding='cp1252') as f2:
                    lines = f2.readlines()
            meta_data['fei_parameters'] = _parse_fei_parameters(lines)

        return meta_data

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_emd_metadata(path, index=0):
        """ Reads important metadata from EMD Berkeley files."""
        with ncempy.io.emd.fileEMD(path) as f:
            meta_data = f.getMetadata(index)
        return meta_data

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_velox_metadata(path, index=0):
        """ Reads important metadata from Velox EMD files."""
        with ncempy.io.emdVelox.fileEMDVelox(path) as f:
            if f.list_data is None:
                return None
            meta_data = f.getMetadata(index)
        return meta_data

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_ser_metadata(path):
        with ncempy.io.ser.fileSER(path) as f:
            # Returns global metadata for the whole file
            meta_data = f.getMetadata()

            # Get additional metadata from the first dataset
            _, extra_metadata = f.getDataset(0)
            meta_data.update(extra_metadata)

            # Get the header information
            meta_data.update(f.head)

            # Clean the dictionary
            for k, v in meta_data.items():
                if isinstance(v, bytes):
                    meta_data[k] = v.decode('UTF8')

            return meta_data

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_emi_metadata(fname):
        return ncempy.io.ser.read_emi(fname)

    @staticmethod
    @functools.lru_cache(maxsize=10, typed=False)
    def get_img_metadata(fname):
        with ncempy.io.smv.fileSMV(fname) as f0:
            meta_data = f0.getMetadata()
        return meta_data

    def on_change_data_filename(self, fname):
        meta_data = read_tem_metadata(fname)

        txt = f'file name = {fname}\n'
        for k, v in meta_data.items():
            if isinstance(v, dict):
                v = json.dumps(v, indent=2, default=str)
            line = f'{k} = {v}\n'
            txt += line
        self.ui.setText(txt)

    def is_file_supported(self, fname):
        ext = Path(fname).suffix
        return ext.lower() in ('.dm3', '.dm4', '.mrc', '.ali', '.rec', '.ser', '.emi', '.img', '.emd')


def read_tem_metadata(fname, dataset_index=0):
    """Read metadata dictionary for a TEM file using TemMetadataView's cached readers."""
    fname_str = str(fname)
    ext = Path(fname_str).suffix.lower()

    meta_data = {'file name': fname_str}
    if ext in ('.dm3', '.dm4'):
        meta_data = TemMetadataView.get_dm_metadata(fname_str, index=dataset_index)
    elif ext in ('.mrc', '.rec', '.ali'):
        meta_data = TemMetadataView.get_mrc_metadata(fname_str)
    elif ext in ('.emd',):
        try:
            meta_data = TemMetadataView.get_emd_metadata(fname_str, index=dataset_index)
        except ncempy.io.emd.NoEmdDataSets:
            velox_meta = TemMetadataView.get_velox_metadata(fname_str, index=dataset_index)
            if velox_meta is not None:
                meta_data = velox_meta
            else:
                meta_data = {'file name': fname_str, 'error': 'No EMD datasets found'}
    elif ext in ('.ser',):
        meta_data = TemMetadataView.get_ser_metadata(fname_str)
    elif ext in ('.emi',):
        meta_data = TemMetadataView.get_emi_metadata(fname_str)
    elif ext in ('.img',):
        meta_data = TemMetadataView.get_img_metadata(fname_str)
    return dict(meta_data)


class TemDataBrowserApp(DataBrowser):
    """DataBrowser subclass that avoids duplicate file loads on view switch."""

    def on_change_data_filename(self):
        fname = self.settings["data_filename"]
        if not Path(fname).is_file():
            print("invalid data_filename", fname)
            return

        print("file", fname)

        if self.settings["auto_select_view"]:
            view_name = self.auto_select_view(fname)
            if view_name != self.current_view.name:
                prev_view_setting = self.settings["view_name"]
                self.settings["view_name"] = view_name
                if prev_view_setting != view_name:
                    # on_change_view_name() already ran setup_view() and loaded fname
                    return
                self.current_view = self.views[view_name]
                self.setup_view(self.current_view)

        self.current_view.on_change_data_filename(fname)


def parse_mcp_args(argv=None):
    """Parse TemDataBrowser MCP CLI switches, returning (mcp_args, remaining_argv)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--mcp',
        action='store_true',
        help='Auto-start the embedded MCP HTTP server on launch',
    )
    parser.add_argument(
        '--mcp-host',
        default='127.0.0.1',
        help='Bind host for the MCP HTTP server (default: 127.0.0.1)',
    )
    parser.add_argument(
        '--mcp-port',
        type=int,
        default=8000,
        help='TCP port for the MCP HTTP server (default: 8000)',
    )
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    return parser.parse_known_args(raw_argv)


def parse_cli_args(argv=None):
    """Parse optional positional startup path without consuming values of --flags."""
    raw = sys.argv[1:] if argv is None else list(argv)
    path = None
    remaining = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == '--':
            if path is None and i + 1 < len(raw):
                path = raw[i + 1]
                remaining.extend(raw[i + 2:])
            else:
                remaining.extend(raw[i + 1:])
            break
        if tok.startswith('-'):
            remaining.append(tok)
            if '=' not in tok and i + 1 < len(raw) and not raw[i + 1].startswith('-'):
                remaining.append(raw[i + 1])
                i += 2
                continue
        elif path is None:
            path = tok
        else:
            remaining.append(tok)
        i += 1
    return argparse.Namespace(path=path), remaining


def _has_flag(args, flag_name):
    prefix = f'{flag_name}='
    return any(a == flag_name or a.startswith(prefix) for a in args)


def create_app(argv=None, qsettings=None):
    """Create and configure the TemDataBrowser application, views, and plugins.

    The optional MCPServerPlugIn (when fastmcp is installed) is attached as
    ``app.mcp_plugin``.
    """
    mcp_args, after_mcp = parse_mcp_args(argv)
    cli_args, remaining = parse_cli_args(after_mcp)

    # DataBrowser.__init__ parses sys.argv[1:] directly via argparse
    orig_argv = sys.argv
    try:
        sys.argv = [orig_argv[0], *remaining]
        app = TemDataBrowserApp(sys.argv)
    finally:
        sys.argv = orig_argv

    app.ui.setWindowTitle("TemDataBrowser")

    # Load views here (last loaded is the first one tried by auto_select_view)
    app.add_view(ArrayImageView(app))
    app.add_view(TemMetadataView(app))
    app.add_view(imageioView(app))
    app.add_view(TemView(app))

    from .fft_plugin import FFTPlugIn
    app.add_plugin(FFTPlugIn(app))

    from .measure_plugin import MeasurePlugIn
    app.add_plugin(MeasurePlugIn(app))

    mcp_plugin = None
    try:
        from .mcp_server import FASTMCP_AVAILABLE, MCPServerPlugIn

        if FASTMCP_AVAILABLE:
            mcp_plugin = MCPServerPlugIn(
                app,
                host=mcp_args.mcp_host,
                port=mcp_args.mcp_port,
            )
            app.add_plugin(mcp_plugin)
            if mcp_args.mcp:
                mcp_plugin.start_server()
        elif mcp_args.mcp:
            raise ImportError(
                "FastMCP is required for --mcp mode. Install with: pip install 'TemDataBrowser[mcp]'"
            )
    except ImportError:
        if mcp_args.mcp:
            raise
    app.mcp_plugin = mcp_plugin

    if qsettings is None:
        qsettings = QtCore.QSettings("TemDataBrowser", "TemDataBrowser")
    app._qsettings = qsettings

    # Restore saved window geometry if available
    saved_geom = qsettings.value("window_geometry")
    if saved_geom is not None:
        app.ui.restoreGeometry(saved_geom)

    # Resolve startup browse_dir and optional startup file
    startup_file = None
    explicit_browse_dir = _has_flag(remaining, '--browse_dir')
    if cli_args.path is not None:
        target = Path(cli_args.path).expanduser().resolve()
        if target.is_dir():
            app.settings['browse_dir'] = str(target)
        elif target.is_file():
            app.settings['browse_dir'] = str(target.parent)
            startup_file = str(target)
        else:
            app.ui.statusbar.showMessage(f'Path not found: {target}', 5000)
    elif not explicit_browse_dir:
        saved_dir = qsettings.value("browse_dir")
        if saved_dir and Path(str(saved_dir)).is_dir():
            app.settings['browse_dir'] = str(saved_dir)
        else:
            app.settings['browse_dir'] = str(Path.home())

    def _save_ui_state():
        browse_dir = str(app.settings['browse_dir'])
        if browse_dir and Path(browse_dir).is_dir():
            qsettings.setValue("browse_dir", browse_dir)
        if app.ui is not None:
            qsettings.setValue("window_geometry", app.ui.saveGeometry())
        qsettings.sync()

    app.save_ui_state = _save_ui_state
    app.qtapp.aboutToQuit.connect(_save_ui_state)

    if startup_file is not None:
        app.settings['data_filename'] = startup_file

    return app


def open_file():
    """Start the graphical user interface from inside a python interpreter."""
    main()


def main(argv=None):
    """ This starts the graphical user interface and loads the views."""
    app = create_app(argv)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
