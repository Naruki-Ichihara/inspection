"""Analysis → Orientation: options, region, and the run with progress.

The computation is :func:`inspection.orientation.analyze` in a worker thread, slab by
slab: only the chosen maps are kept (4 bytes per voxel each). When it finishes, the
dialog holds a :class:`ResultLayer` for the Results panel.
"""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from inspection.gui.import_dialog import available_memory
from inspection.gui.results import ResultLayer
from inspection.gui.state import ViewerState
from inspection.gui.worker import ReadWorker, start_read
from inspection.orientation import analyze, block_memory
from inspection.structure_tensor import _halo

__all__ = ["OrientationDialog"]

_STORE = ("inspection", "inspection")
_SLAB_BUDGET = 1e9  # bytes of working memory per slab
_CHOICES = (
    ("theta", "Polar angle θ (from z)"),
    ("phi", "Azimuth φ (in the x-y plane)"),
    ("tilts", "Tilts in x and y (projected on x-z, y-z)"),
    ("angle", "Angle to a reference direction"),
    ("anisotropy", "Anisotropy (confidence)"),
)


def _qsettings() -> QSettings:
    return QSettings(*_STORE)


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


class OrientationDialog(QDialog):
    """Options of an orientation run; ``layer`` holds the result after ``Accepted``."""

    def __init__(self, state: ViewerState, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Orientation")
        self.setModal(True)
        self.state = state
        self.layer: ResultLayer | None = None
        self._thread = None
        self._worker: ReadWorker | None = None

        # region
        self.region = QComboBox()
        self.region.addItem("Whole volume")
        for roi in state.rois:
            self.region.addItem(roi.name)
        if state.selected_roi is not None:
            self.region.setCurrentIndex(state.selected_roi + 1)
        self.region.currentIndexChanged.connect(self._estimate)

        # scale
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0.3, 100.0)
        self.sigma.setDecimals(2)
        self.sigma.setSingleStep(0.5)
        self.sigma.setSuffix(" voxels")
        self.sigma.setToolTip(
            "Integration scale: the standard deviation of the Gaussian window averaging\n"
            "the gradients. About the fibre diameter follows single fibres; larger values\n"
            "average over bundles."
        )
        self.sigma.valueChanged.connect(self._estimate)
        self.sigma_mm = QLabel()
        self.sigma_mm.setStyleSheet("color: gray")

        # outputs
        self.outputs: dict[str, QCheckBox] = {}
        out_box = QGroupBox("Outputs")
        v = QVBoxLayout(out_box)
        for key, label in _CHOICES:
            check = QCheckBox(label)
            check.toggled.connect(self._outputs_changed)
            self.outputs[key] = check
            v.addWidget(check)

        # reference of the angle map
        self.ref_mean = QRadioButton("Mean direction of the region")
        self.ref_custom = QRadioButton("Direction (z, y, x)")
        group = QButtonGroup(self)
        group.addButton(self.ref_mean)
        group.addButton(self.ref_custom)
        self.ref_mean.setChecked(True)
        self.ref_mean.toggled.connect(self._estimate)
        self.ref_vec = []
        row = QHBoxLayout()
        row.addWidget(self.ref_custom)
        for value in (1.0, 0.0, 0.0):
            s = QDoubleSpinBox()
            s.setRange(-1e3, 1e3)
            s.setDecimals(3)
            s.setValue(value)
            self.ref_vec.append(s)
            row.addWidget(s)
        self.ref_box = QGroupBox("Reference of the angle map")
        rv = QVBoxLayout(self.ref_box)
        rv.addWidget(self.ref_mean)
        rv.addLayout(row)

        # advanced
        self.mode = QComboBox()
        self.mode.addItems(["nearest", "reflect", "mirror", "constant"])
        self.mode.setToolTip("How the filters continue the volume beyond its faces")
        self.chunk = QSpinBox()
        self.chunk.setRange(0, 100000)
        self.chunk.setSpecialValueText("Auto")
        self.chunk.setSuffix(" slices")
        self.chunk.setToolTip(
            "Auto: the region is cut into cubic blocks of about 1 GB of working memory.\n"
            "A number: slabs of that many slices, whole along y and x (more memory).\n"
            "The result does not depend on it."
        )
        self.threads = QSpinBox()
        self.threads.setRange(1, max(1, os.cpu_count() or 1))
        self.threads.setValue(min(8, os.cpu_count() or 1))
        self.threads.setToolTip(
            "Blocks computed at the same time. Each needs its own working memory;\n"
            "beyond about 8 the gain is small. The result does not depend on it."
        )
        self.threads.valueChanged.connect(self._estimate)
        adv = QGroupBox("Advanced")
        form = QFormLayout(adv)
        form.addRow("Boundary", self.mode)
        form.addRow("Blocks", self.chunk)
        form.addRow("Threads", self.threads)

        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.run_button = QPushButton("Run")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self._run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)

        top = QFormLayout()
        top.addRow("Region", self.region)
        sig = QHBoxLayout()
        sig.addWidget(self.sigma)
        sig.addWidget(self.sigma_mm, 1)
        top.addRow("Scale σ", sig)
        buttons = QHBoxLayout()
        buttons.addWidget(self.progress, 1)
        buttons.addStretch(0)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.run_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(out_box)
        layout.addWidget(self.ref_box)
        layout.addWidget(adv)
        layout.addWidget(self.estimate)
        layout.addLayout(buttons)
        self._restore()
        self._outputs_changed()

    # --- options ------------------------------------------------------------------------

    def _restore(self) -> None:
        q = _qsettings()
        self.sigma.setValue(float(q.value("orientation/sigma", 2.0)))
        chosen = q.value("orientation/outputs", "theta,phi")
        chosen = chosen.split(",") if isinstance(chosen, str) else list(chosen)
        for key, check in self.outputs.items():
            check.setChecked(key in chosen)
        self.mode.setCurrentText(q.value("orientation/mode", "nearest"))
        threads = int(q.value("orientation/threads", self.threads.value()))
        self.threads.setValue(min(threads, self.threads.maximum()))

    def _remember(self) -> None:
        q = _qsettings()
        q.setValue("orientation/sigma", self.sigma.value())
        q.setValue(
            "orientation/outputs", ",".join(k for k, c in self.outputs.items() if c.isChecked())
        )
        q.setValue("orientation/mode", self.mode.currentText())
        q.setValue("orientation/threads", self.threads.value())

    def restore(self, layer) -> str:
        """The settings of an earlier run (Results → Edit); returns what could not be
        restored, or ""."""
        p, s = layer.params, self.state
        note = ""
        if layer.region == "Whole volume":
            self.region.setCurrentIndex(0)
        else:
            bounds = tuple(layer.maps.bounds)
            named = [i for i, r in enumerate(s.rois) if r.name == layer.region]
            same = [i for i in named if tuple(s.rois[i].bounds(s.shape)) == bounds]
            if not named:
                note = f"The region {layer.region} is gone."
            else:
                self.region.setCurrentIndex((same or named)[0] + 1)
                if not same:
                    note = f"The region {layer.region} has changed since the run."
        self.sigma.setValue(float(p["sigma"]))
        names = set(p.get("outputs", ()))
        for key, check in self.outputs.items():
            check.setChecked(("tilt_x" in names) if key == "tilts" else key in names)
        reference = p.get("reference", "mean")
        if reference == "mean":
            self.ref_mean.setChecked(True)
        else:
            self.ref_custom.setChecked(True)
            for spin, v in zip(self.ref_vec, reference, strict=True):
                spin.setValue(float(v))
        self.mode.setCurrentText(p.get("mode", "nearest"))
        self.chunk.setValue(int(p.get("chunk_size") or 0))
        if p.get("workers"):
            self.threads.setValue(min(int(p["workers"]), self.threads.maximum()))
        self.setWindowTitle(f"Orientation: editing {layer.name}")
        self.run_button.setText("Run again")
        return note

    def _roi(self):
        i = self.region.currentIndex()
        return None if i == 0 else self.state.rois[i - 1]

    def output_names(self) -> list[str]:
        names = []
        for key, check in self.outputs.items():
            if check.isChecked():
                names += ["tilt_x", "tilt_y"] if key == "tilts" else [key]
        return names

    def _outputs_changed(self) -> None:
        self.ref_box.setEnabled(self.outputs["angle"].isChecked())
        self._estimate()

    def _estimate(self) -> None:
        s = self.state
        sz, sy, sx = s.spacing
        sig = self.sigma.value()
        text = f"= {sig * sx:.4g} mm"
        if not (sz == sy == sx):
            text += f" in x ({sig * sy:.4g} in y, {sig * sz:.4g} in z: σ is in voxels)"
        self.sigma_mm.setText(text)
        names = self.output_names()
        self.run_button.setEnabled(bool(names) and s.volume is not None)
        if s.volume is None:
            return
        roi = self._roi()
        if roi is None:
            n, nz_region = int(np.prod(s.shape)), s.shape[0]
        else:
            b = roi.bounds(s.shape)
            n = int(np.prod([x.stop - x.start for x in b]))
            nz_region = b[0].stop - b[0].start
        extra = 2 if ("angle" in names and self.ref_mean.isChecked()) else 0
        threads = self.threads.value()
        if self.chunk.value():
            per_block = (self.chunk.value() + 2 * _halo(sig)) * (n / max(1, nz_region)) * 100
        else:
            per_block = block_memory(sig, _SLAB_BUDGET)
        need = n * 4 * (len(names) + extra) + threads * per_block
        self._need = need
        free = available_memory()
        text = (
            f"Memory: about {_gb(need)} ({len(names)} map(s) of {n:,} voxels, "
            f"plus {threads} block(s) of {_gb(per_block)} working memory)"
        )
        if free is not None:
            text += f"; available {_gb(free)}"
            if need > 0.9 * free:
                text += "<br><span style='color:#c2410c'>More than the memory available.</span>"
        self.estimate.setText(text)

    # --- running ------------------------------------------------------------------------

    def _run(self) -> None:
        s = self.state
        names = self.output_names()
        roi = self._roi()
        reference = (
            "mean" if self.ref_mean.isChecked() else tuple(spin.value() for spin in self.ref_vec)
        )
        if reference != "mean" and not any(reference):
            QMessageBox.warning(self, "Orientation", "The reference direction is zero.")
            return
        params = {
            "sigma": self.sigma.value(),
            "outputs": names,
            "reference": reference,
            "mode": self.mode.currentText(),
            "chunk_size": self.chunk.value() or None,
            "workers": self.threads.value(),
        }
        self._params = params
        self._region_name = "Whole volume" if roi is None else roi.name
        self._remember()
        volume = s.volume

        def run(progress=None):
            return analyze(
                volume,
                params["sigma"],
                roi=roi,
                outputs=names,
                reference=reference,
                mode=params["mode"],
                chunk_size=params["chunk_size"],
                memory_budget=_SLAB_BUDGET,
                workers=params["workers"],
                progress=progress,
            )

        self._set_busy(True)
        self._thread, self._worker = start_read(
            self,
            run,
            int(getattr(self, "_need", 0)),
            "Use fewer threads, a smaller slab or a smaller region.",
        )
        self._worker.progressed.connect(self._progressed)
        self._worker.done.connect(self._done)
        self._worker.failed.connect(self._failed)
        self._worker.cancelled.connect(self._stopped)
        self._thread.start()

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.progress.setValue(0)
        self.run_button.setEnabled(not busy)
        for w in self.findChildren(QGroupBox):
            w.setEnabled(not busy)
        self.region.setEnabled(not busy)
        self.sigma.setEnabled(not busy)
        self.cancel_button.setText("Stop" if busy else "Cancel")
        if not busy:
            self._outputs_changed()

    def _progressed(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.progress.setFormat(f"block %v / {total}")

    def _wait(self) -> None:
        if self._thread is not None:
            self._thread.wait()
            self._thread = None
            self._worker = None

    def _done(self, maps) -> None:
        self._wait()
        sigma = self._params["sigma"]
        self.layer = ResultLayer(
            name=f"Orientation · {self._region_name} · σ {sigma:g}",
            region=self._region_name,
            params=self._params,
            maps=maps,
        )
        self.accept()

    def _failed(self, message: str) -> None:
        self._wait()
        self._set_busy(False)
        QMessageBox.critical(self, "Orientation", message)

    def _stopped(self) -> None:
        self._wait()
        self._set_busy(False)

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.stop = True
        else:
            self.reject()

    def reject(self) -> None:
        if self._worker is not None:
            self._worker.stop = True
            self._wait()
        super().reject()
