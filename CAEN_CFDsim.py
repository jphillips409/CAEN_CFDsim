######################################################################
# Written by Johnathan Phillips
# Date: 12/10/2026
# Purpose:
#    To simulate the effects of digitization granularity on the 
#    constant fraction discriminator timestamp of a digitized
#    signal.
#
######################################################################

import sys
from pathlib import Path
import numpy as np
from scipy.special import erfc, erfcx

# Import PySide6 BEFORE pyqtgraph so pyqtgraph binds to PySide6 automatically
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QSlider,
    QDoubleSpinBox,
    QCheckBox,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QSplitter,
)
import pyqtgraph as pg

# Clean light theme matching standard scientific figures
pg.setConfigOptions(antialias=True, background="w", foreground="k")


def LEShape(x, b, a, s, t0, tau):
    """Exponentially modified Gaussian (numerically stable across delays and sampling)."""
    x = np.asarray(x, dtype=np.float64)
    u = (s / (np.sqrt(2.0) * tau)) - ((x - t0) / (np.sqrt(2.0) * s))
    out = np.empty_like(u, dtype=np.float64)

    pos = u >= 0.0
    if np.any(pos):
        out[pos] = np.exp(-((x[pos] - t0) ** 2) / (2.0 * s**2)) * erfcx(u[pos])
    if np.any(~pos):
        out[~pos] = np.exp((s**2 / (2.0 * tau**2)) - ((x[~pos] - t0) / tau)) * erfc(u[~pos])

    return b + (a / 2.0) * out


def run_cfd_sim(shapepar, cfdf, cfdd, tstep, cfdstep_ps, tend=120.0, discrete_delay=False):
    """Compute single-event CFD traces and the full clock-cycle fine-time mapping."""
    tarr = np.arange(0.0, tend + 1e-12, tstep)
    cfdstep_ns = cfdstep_ps / 1000.0
    # Keep at least 200 samples across the cycle even when tstep <= cfdstep_ns
    cfdnum = max(200, int(round(tstep / cfdstep_ns)))
    cfd_rt = np.linspace(0.0, tstep, cfdnum, endpoint=False)

    b, a, s, t0, tau = shapepar

    # --- 1. Single-event traces (left plot) ---
    pulse = LEShape(tarr, b, a, s, t0, tau)
    if discrete_delay:
        d_pts = max(1, int(round(cfdd / tstep)))
        pulsedel = np.zeros_like(pulse)
        if d_pts < len(pulse):
            pulsedel[d_pts:] = -pulse[:-d_pts]
    else:
        pulsedel = LEShape(tarr, b, -a, s, t0 + cfdd, tau)

    pulseatt = pulse * cfdf
    cfdtr = pulseatt + pulsedel

    first_peak_idx = int(np.argmin(cfdtr) if a < 0 else np.argmax(cfdtr))
    search_cfd = cfdtr[first_peak_idx:]
    search_t = tarr[first_peak_idx:]
    sc = np.where(np.diff(np.signbit(search_cfd)))[0]
    if len(sc) > 0:
        i0 = sc[0]
        zc_idx = first_peak_idx + i0
        y0, y1 = search_cfd[i0], search_cfd[i0 + 1]
        t_zc = search_t[i0] - y0 * (search_t[i0 + 1] - search_t[i0]) / (y1 - y0)
    else:
        zc_idx = None
        t_zc = np.nan

    # --- 2. Fast local-window clock-cycle scan (right plots) ---
    cfd_it = np.full(cfdnum, np.nan)
    if zc_idx is not None:
        lo = max(0, zc_idx - 4)
        hi = min(len(tarr), zc_idx + 8)
        t_local = tarr[lo:hi]

        x_local = t_local[None, :] - cfd_rt[:, None]
        pulses_2d = LEShape(x_local, b, a, s, t0, tau)

        if discrete_delay:
            d_pts = max(1, int(round(cfdd / tstep)))
            shift_ns = d_pts * tstep
            pulsedel_2d = np.where(
                (t_local[None, :] - shift_ns) >= -1e-12,
                -LEShape(x_local - shift_ns, b, a, s, t0, tau),
                0.0,
            )
        else:
            pulsedel_2d = LEShape(x_local, b, -a, s, t0 + cfdd, tau)

        cfd_2d = pulses_2d * cfdf + pulsedel_2d

        if a < 0:
            valid = (cfd_2d[:, :-1] <= 0.0) & (cfd_2d[:, 1:] > 0.0)
        else:
            valid = (cfd_2d[:, :-1] >= 0.0) & (cfd_2d[:, 1:] < 0.0)

        has_zc = np.any(valid, axis=1)
        i0_vec = np.argmax(valid, axis=1)

        rows = np.where(has_zc)[0]
        if len(rows) > 0:
            idx0 = i0_vec[rows]
            y0 = cfd_2d[rows, idx0]
            y1 = cfd_2d[rows, idx0 + 1]
            t_0 = t_local[idx0]
            t_1 = t_local[idx0 + 1]
            denom = y1 - y0
            good = denom != 0
            cfd_it[rows[good]] = t_0[good] - y0[good] * (t_1[good] - t_0[good]) / denom[good]

    # --- 3. Exact sub-step alignment to clock boundary (zero diagonal offset) ---
    if np.all(np.isfinite(cfd_it)):
        rt_closed = np.append(cfd_rt, tstep)
        it_closed = np.append(cfd_it, cfd_it[0] + tstep)

        boundary = np.ceil(cfd_it[0] / tstep) * tstep
        cross = np.where((it_closed[:-1] <= boundary) & (it_closed[1:] >= boundary))[0]
        if len(cross) > 0:
            k = int(cross[0])
            y0, y1 = it_closed[k], it_closed[k + 1]
            frac = 0.0 if y1 == y0 else (boundary - y0) / (y1 - y0)
            rt_0 = rt_closed[k] + frac * (rt_closed[k + 1] - rt_closed[k])

            rt_aligned = np.concatenate((cfd_rt[k + 1:] - rt_0, cfd_rt[:k + 1] - rt_0 + tstep))
            cfd_aligned = np.concatenate((cfd_it[k + 1:] - boundary, cfd_it[:k + 1] - boundary + tstep))

            # Anchor exact clock-cycle boundaries cleanly at (0, 0) and (Ts, Ts)
            if rt_aligned[0] > 1e-12:
                rt_aligned = np.concatenate(([0.0], rt_aligned))
                cfd_aligned = np.concatenate(([0.0], cfd_aligned))
            if rt_aligned[-1] < tstep - 1e-12:
                rt_aligned = np.concatenate((rt_aligned, [tstep]))
                cfd_aligned = np.concatenate((cfd_aligned, [tstep]))
        else:
            rt_aligned = cfd_rt
            cfd_aligned = np.mod(cfd_it, tstep)
    else:
        rt_aligned = cfd_rt
        cfd_aligned = np.mod(cfd_it, tstep)

    return {
        "tarr": tarr,
        "pulseatt": pulseatt,
        "pulsedel": pulsedel,
        "cfdtr": cfdtr,
        "t_zc": t_zc,
        "cfd_rt": rt_aligned,
        "cfd_aligned": cfd_aligned,
        "tstep": tstep,
    }


class CFDSimWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Digital CFD Timing Simulator (PySide6 + PyQtGraph)")
        self.resize(1360, 780)

        # Load pTerp_shape.txt automatically if present; otherwise use a fallback shape
        self.shape_path = Path("pTerp_shape.txt")
        if self.shape_path.exists():
            self.shapepar = np.loadtxt(self.shape_path, comments="#")
            self.shape_label_text = f"Shape: {self.shape_path.name}"
        else:
            self.shapepar = np.array([0.0, -7000.0, 1.2, 35.0, 5.0])
            self.shape_label_text = "Shape: Built-in fallback (click Load Shape File to open pTerp_shape.txt)"

        self.last_result = None
        self._last_tstep = None

        self._build_ui()
        self.update_plots(reset_ranges=True)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 6)
        main_layout.setSpacing(8)

        # --- Parameter Controls Grid ---
        ctrl_grid = QGridLayout()
        ctrl_grid.setColumnStretch(1, 1)

        self.spin_cfdf = self._add_param_row(
            ctrl_grid, 0, "CFD Fraction:", 0.05, 1.0, 0.75, step=0.01, decimals=2
        )
        self.spin_cfdd = self._add_param_row(
            ctrl_grid, 1, "CFD Delay (ns):", 0.50, 16.00, 2.00, step=0.05, decimals=2
        )
        self.spin_tstep = self._add_param_row(
            ctrl_grid, 2, "Sampling Period Ts (ns):", 0.001, 10.000, 2.00, step=0.001, decimals=3
        )
        self.spin_cfdstep = self._add_param_row(
            ctrl_grid, 3, "Real-Time Granularity (ps):", 0.5, 50.0, 2.0, step=0.5, decimals=1
        )
        main_layout.addLayout(ctrl_grid)

        # --- Checkboxes & Action Buttons ---
        opt_row = QHBoxLayout()

        self.chk_discrete = QCheckBox("Discrete FPGA delay (int × Ts)")
        self.chk_offsets = QCheckBox("Offset traces (-500 / -5000)")
        self.chk_offsets.setChecked(True)
        self.chk_markers = QCheckBox("Show sample points")
        self.chk_ideal = QCheckBox("Show ideal y = x")
        self.chk_ideal.setChecked(True)

        for chk in (self.chk_discrete, self.chk_offsets, self.chk_markers, self.chk_ideal):
            chk.stateChanged.connect(lambda _s: self.update_plots())
            opt_row.addWidget(chk)

        opt_row.addStretch(1)

        btn_reset = QPushButton("Reset Views")
        btn_reset.clicked.connect(self.reset_views)
        btn_load = QPushButton("Load Shape File...")
        btn_load.clicked.connect(self.load_shape)
        btn_save = QPushButton("Save Spline Knots...")
        btn_save.clicked.connect(self.save_knots)

        opt_row.addWidget(btn_reset)
        opt_row.addWidget(btn_load)
        opt_row.addWidget(btn_save)
        main_layout.addLayout(opt_row)

        # --- Resizable Side-by-Side PyQtGraph Plots ---
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Plot: CFD Traces
        self.plot_tr = pg.PlotWidget()
        self.plot_tr.setLabel("bottom", "Time", units="ns")
        self.plot_tr.setLabel("left", "Pulse (channels)")
        self.plot_tr.showGrid(x=True, y=True, alpha=0.25)
        self.plot_tr.setClipToView(True)
        self.plot_tr.setDownsampling(auto=True, mode="peak")
        self.plot_tr.addLegend(offset=(10, 10))

        self.curve_att = self.plot_tr.plot(
            pen=pg.mkPen("#1f77b4", width=2),
            symbolBrush="#1f77b4",
            symbolPen="#1f77b4",
            symbolSize=5,
            name="Attenuated",
        )
        self.curve_del = self.plot_tr.plot(
            pen=pg.mkPen("#ff7f0e", width=2),
            symbolBrush="#ff7f0e",
            symbolPen="#ff7f0e",
            symbolSize=5,
            name="Delayed & Inverted",
        )
        self.curve_cfd = self.plot_tr.plot(
            pen=pg.mkPen("#2ca02c", width=2),
            symbolBrush="#2ca02c",
            symbolPen="#2ca02c",
            symbolSize=5,
            name="CFD Sum",
        )
        self.zc_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#555555", width=1.4, style=Qt.PenStyle.DotLine),
            label="ZC = {value:.3f} ns",
            labelOpts={"position": 0.92, "color": "#333333", 'anchors':[(-0.2,0),(-0.2,0)]},
        )
        self.plot_tr.addItem(self.zc_line)

        # Upper Plot: Real Fine Time vs. CFD Fine Time
        self.plot_ft = pg.PlotWidget()
        self.plot_ft.setLabel("bottom", "Real Fine Time", units="ns")
        self.plot_ft.setLabel("left", "CFD Fine Time", units="ns")
        self.plot_ft.showGrid(x=True, y=True, alpha=0.25)
        self.plot_ft.addLegend(offset=(10, 10))

        self.curve_ft = self.plot_ft.plot(
            pen=pg.mkPen("#1f77b4", width=3),
            name="Simulated CFD",
        )
        self.curve_ideal = self.plot_ft.plot(
            pen=pg.mkPen("#7f7f7f", width=2, style=Qt.PenStyle.DashLine),
            name="Ideal (y = x)",
        )

        # Bottom Plot: Real Fine Time - CFD fine time
        self.plot_nonlin = pg.PlotWidget()
        self.plot_nonlin.setLabel("bottom", "Real Fine Time", units="ns")
        self.plot_nonlin.setLabel("left", "Ideal Time - CFD Time", units="ns")
        self.plot_nonlin.showGrid(x=True, y=True, alpha=0.25)
        self.plot_nonlin.addLegend(offset=(10, 2))

        self.curve_nonlin0 = self.plot_nonlin.plot(
            pen=pg.mkPen('black', width=2, style=Qt.PenStyle.DashLine),
            name="Zero Line",
        )

        self.curve_nonlin = self.plot_nonlin.plot(
            pen=pg.mkPen('red', width=3),
            name="Ideal - Simulated CFD",
        )

        # Align left axes cleanly between the stacked right-hand plots
        self.plot_ft.getAxis("left").setWidth(58)
        self.plot_nonlin.getAxis("left").setWidth(58)

        # Right column container with 2/3 : 1/3 vertical stretch
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.plot_ft, stretch=2)
        right_layout.addWidget(self.plot_nonlin, stretch=1)

        splitter.addWidget(self.plot_tr)
        splitter.addWidget(right_panel)
        splitter.setSizes([690, 690])
        main_layout.addWidget(splitter, stretch=1)

        # splitter.addWidget(self.plot_tr)
        # splitter.addWidget(self.plot_ft)
        # splitter.setSizes([680, 680])
        # main_layout.addWidget(splitter, stretch=1)

        # Status bar for live metrics
        self.statusBar().showMessage(self.shape_label_text)

    def _add_param_row(self, grid, row, label_text, vmin, vmax, init, step, decimals):
        lbl = QLabel(label_text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        scale = int(round(1.0 / step))
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(int(round(vmin * scale)), int(round(vmax * scale)))
        slider.setValue(int(round(init * scale)))

        spin = QDoubleSpinBox()
        spin.setRange(vmin, vmax)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(init)
        spin.setFixedWidth(90)

        def on_slider(ival):
            spin.blockSignals(True)
            spin.setValue(ival / scale)
            spin.blockSignals(False)
            self.update_plots()

        def on_spin(fval):
            slider.blockSignals(True)
            slider.setValue(int(round(fval * scale)))
            slider.blockSignals(False)
            self.update_plots()

        slider.valueChanged.connect(on_slider)
        spin.valueChanged.connect(on_spin)

        grid.addWidget(lbl, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(spin, row, 2)
        return spin

    def reset_views(self):
        self.plot_tr.autoRange()
        tstep = self.spin_tstep.value()
        self.plot_ft.setXRange(0.0, tstep, padding=0.02)
        self.plot_ft.setYRange(0.0, tstep, padding=0.02)
        self.plot_nonlin.setXRange(0.0, tstep, padding=0.02)
        self.plot_nonlin.setYRange(-tstep, tstep, padding=0.02)

    def load_shape(self):
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Select Pulse Shape Parameter File",
            "",
            "Text files (*.txt);;All files (*.*)",
        )
        if not fname:
            return
        try:
            par = np.loadtxt(fname, comments="#")
            if par.shape != (5,):
                raise ValueError(f"Expected 5 LEShape parameters, got shape {par.shape}")
            self.shapepar = par
            self.shape_label_text = f"Shape: {Path(fname).name}"
            self.update_plots(reset_ranges=True)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))

    def save_knots(self):
        if self.last_result is None:
            return
        res = self.last_result
        cfd_aligned = res["cfd_aligned"]
        cfd_rt = res["cfd_rt"]
        Ts_ps = res["tstep"] * 1000.0

        if not np.all(np.isfinite(cfd_aligned)):
            QMessageBox.warning(self, "Invalid Curve", "Cannot export knots: missing zero crossings.")
            return

        default_name = (
            f"cfd_spline_knots_Delay{self.spin_cfdd.value():.2f}ns_"
            f"Frac{self.spin_cfdf.value():.2f}.txt"
        )
        fname, _ = QFileDialog.getSaveFileName(
            self,
            "Save CFD Spline Knots",
            default_name,
            "Text files (*.txt);;All files (*.*)",
        )
        if not fname:
            return

        stride = max(1, len(cfd_aligned) // 200)
        x_knots = np.concatenate(([0.0], cfd_aligned[::stride] * 1000.0, [Ts_ps]))
        y_knots = np.concatenate(([0.0], cfd_rt[::stride] * 1000.0, [Ts_ps]))
        x_knots, idx = np.unique(x_knots, return_index=True)
        y_knots = y_knots[idx]

        np.savetxt(fname, np.column_stack((x_knots, y_knots)), header="cfd_fine_ps real_fine_ps")
        QMessageBox.information(self, "Saved", f"Saved {len(x_knots)} knots to:\n{fname}")

    def update_plots(self, reset_ranges=False):
        cfdf = self.spin_cfdf.value()
        cfdd = self.spin_cfdd.value()
        tstep = self.spin_tstep.value()
        cfdstep_ps = self.spin_cfdstep.value()
        discrete = self.chk_discrete.isChecked()

        res = run_cfd_sim(self.shapepar, cfdf, cfdd, tstep, cfdstep_ps, discrete_delay=discrete)
        self.last_result = res

        # --- Update Left Plot (in-place via setData) ---
        off_att = -500.0 if self.chk_offsets.isChecked() else 0.0
        off_cfd = -5000.0 if self.chk_offsets.isChecked() else 0.0
        sym = "o" if self.chk_markers.isChecked() else None

        self.curve_att.setData(res["tarr"], res["pulseatt"] + off_att, symbol=sym)
        self.curve_del.setData(res["tarr"], res["pulsedel"], symbol=sym)
        self.curve_cfd.setData(res["tarr"], res["cfdtr"] + off_cfd, symbol=sym)

        if np.isfinite(res["t_zc"]):
            self.zc_line.setPos(res["t_zc"])
            self.zc_line.setVisible(True)
        else:
            self.zc_line.setVisible(False)

        self.plot_tr.setTitle(
            f"CFD Traces (Frac={cfdf:.2f}, Delay={cfdd:.2f} ns, Ts={tstep:.2f} ns)"
        )

        # --- Update Right Plot (in-place via setData) ---
        self.curve_ft.setData(res["cfd_rt"], res["cfd_aligned"])
        if self.chk_ideal.isChecked():
            self.curve_ideal.setData([0.0, tstep], [0.0, tstep])
            self.curve_ideal.setVisible(True)

            self.curve_nonlin.setData(res["cfd_rt"], res["cfd_rt"] - res["cfd_aligned"])
            self.curve_nonlin.setVisible(True)

            self.curve_nonlin0.setData([0,tstep], [0,0])
            self.curve_nonlin0.setVisible(True)
        else:
            self.curve_ideal.setVisible(False)
            self.curve_nonlin.setVisible(False)
            self.curve_nonlin0.setVisible(False)

        self.plot_ft.setTitle(
            f"Fine-Time Non-Linearity ({len(res['cfd_rt'])} pts, Δt={cfdstep_ps:.1f} ps)"
        )

        self.plot_nonlin.setTitle(
            f"Fine-Time Non-Linearity (Ideal - CFD) ({len(res['cfd_rt'])} pts, Δt={cfdstep_ps:.1f} ps)"
        )

        # Only re-scale axes on first load or when Ts changes so user zoom stays intact
        if reset_ranges:
            self.plot_tr.autoRange()
        if reset_ranges or self._last_tstep != tstep:
            self.plot_ft.setXRange(0.0, tstep, padding=0.02)
            self.plot_ft.setYRange(0.0, tstep, padding=0.02)
            self.plot_nonlin.setXRange(0.0, tstep, padding=0.02)
            self.plot_nonlin.setYRange(-tstep, tstep, padding=0.02)
            self._last_tstep = tstep

        # --- Update Metrics Status Bar ---
        rate_msps = 1000.0 / tstep
        valid_mask = np.isfinite(res["cfd_aligned"])
        if np.all(valid_mask) and len(res["cfd_rt"]) > 2:
            d_cfd = np.diff(res["cfd_aligned"])
            d_rt = np.diff(res["cfd_rt"])
            good_steps = d_cfd > -0.5 * tstep
            slopes = d_cfd[good_steps] / d_rt[good_steps]
            min_s, max_s = np.min(slopes), np.max(slopes)
            p2p_nl = np.ptp((res["cfd_aligned"] - res["cfd_rt"]) * 1000.0)
            metrics = (
                f"Rate: {rate_msps:.0f} MS/s | ZC: {res['t_zc']:.3f} ns | "
                f"Slope min/max: {min_s:.2f} / {max_s:.2f} | "
                f"Peak-to-Peak Non-Linearity: {p2p_nl:.1f} ps"
            )
        else:
            metrics = f"Rate: {rate_msps:.0f} MS/s | Warning: No zero-crossing found for some clock phases"

        self.statusBar().showMessage(f"{self.shape_label_text}   ||   {metrics}")

    def closeEvent(self, event):
        # Clear plot data and PyQtGraph graphics caches
        self.plot_tr.clear()
        self.plot_tr.close()
        # (Also call .clear() and .close() on the right-hand plot widget)
        self.plot_ft.clear()
        self.plot_ft.close()
        self.plot_nonlin.clear()
        self.plot_nonlin.close()
        # Drop references to simulation arrays
        self.last_result = None
        self.deleteLater()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = CFDSimWindow()
    win.show()
    sys.exit(app.exec())