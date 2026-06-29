import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QGridLayout, QLabel, QMainWindow, QPushButton, QWidget


UPDATE_MS = 16
DISPLAY_RANGE_DEG = 30.0
CENTER_DEADBAND_DEG = 0.3
TRIAL_LOG_PATH = Path("mock_trunk_stability_trials.csv")
STABLE_RECOVERY_DEG = 3.0
STABLE_RECOVERY_SECONDS = 0.5

# Each task gets its own tolerance so easy holds and dynamic drills are judged fairly.
TASK_THRESHOLDS = {
    "Quiet standing - 30 s": 6.0,
    "Feet together standing - 30 s": 8.0,
    "Seated unsupported hold - 30 s": 8.0,
    "Seated leg raise - left/right": 10.0,
    "Sit-to-stand - 5 reps": 12.0,
    "Standing march - 10 reps": 12.0,
}

# Side options support bilateral tasks and left/right comparison trials.
SIDE_OPTIONS = ["Both / none", "Left", "Right"]

# Mock timing anchor used to generate repeatable movement cycles.
mock_start_time = time.time()


@dataclass
class Pose:
    # Current dashboard-ready posture values in degrees.
    back_roll: float = 0.0
    back_pitch: float = 0.0
    hip_roll: float = 0.0
    hip_pitch: float = 0.0
    relative_roll: float = 0.0
    relative_pitch: float = 0.0
    score: float = 0.0
    status: str = "WAITING"
    age_ms: int = 0


@dataclass
class TrialSample:
    # One captured pose sample from an assessment recording.
    elapsed_s: float
    relative_roll: float
    relative_pitch: float
    relative_mag: float
    score: float


@dataclass
class TrialMetrics:
    # Summary values shown in the trial panel and written to CSV.
    duration_s: float = 0.0
    sample_count: int = 0
    rms_deg: float = 0.0
    p95_deg: float = 0.0
    peak_deg: float = 0.0
    outside_pct: float = 0.0
    path_deg: float = 0.0
    velocity_deg_s: float = 0.0
    recovery_s: float | None = None


def apply_center_deadband(value):
    # Treat tiny near-neutral values as sensor noise.
    if abs(value) < CENTER_DEADBAND_DEG:
        return 0.0

    return value


def reset_mock_motion():
    # Restart the mock waveform so demos begin from a known phase.
    global mock_start_time
    mock_start_time = time.time()


def smoothstep(value):
    # Smoothly eases simulated movement in and out of each excursion.
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def pulse(t, start, rise, hold, fall, amplitude):
    # Generate one controlled lean event with a rise, hold, and recovery.
    if t < start:
        return 0.0

    # Work in event-local time so each phase can be described cleanly.
    elapsed = t - start
    if elapsed < rise:
        return amplitude * smoothstep(elapsed / rise)

    elapsed -= rise
    if elapsed < hold:
        return amplitude

    elapsed -= hold
    if elapsed < fall:
        return amplitude * (1.0 - smoothstep(elapsed / fall))

    return 0.0


def compute_mock_relative_motion():
    # Build a 20-second loop of side and forward compensation events.
    t = (time.time() - mock_start_time) % 20.0

    # Side leans alternate directions so the bar meters and gauge show both signs.
    side = (
        pulse(t, 2.0, 0.9, 1.1, 0.9, 17.0)
        + pulse(t, 6.0, 0.9, 1.1, 0.9, -17.0)
        + 1.2 * math.sin(t * 2.8)
    )
    # Forward and backward events are offset from side events to make demos readable.
    forward = (
        pulse(t, 10.0, 0.9, 1.1, 0.9, 18.0)
        + pulse(t, 14.0, 0.9, 1.1, 0.9, -18.0)
        + 0.9 * math.sin(t * 2.1 + 1.4)
    )

    return apply_center_deadband(side), apply_center_deadband(forward)


def compute_pose():
    # Combine simulated trunk motion with small hip motion for dashboard testing.
    relative_roll, relative_pitch = compute_mock_relative_motion()

    # Hip motion stays smaller than trunk motion so compensation remains visible.
    hip_roll = apply_center_deadband(1.4 * math.sin(time.time() * 1.3))
    hip_pitch = apply_center_deadband(1.1 * math.cos(time.time() * 1.1))
    back_roll = apply_center_deadband(relative_roll + hip_roll)
    back_pitch = apply_center_deadband(relative_pitch + hip_pitch)
    score = abs(relative_roll) + abs(relative_pitch)

    # Match the live app's simple status bands for a realistic mock workflow.
    if score < 8:
        status = "GOOD"
    elif score < 15:
        status = "WATCH"
    else:
        status = "HAPTIC FEEDBACK"

    return Pose(
        back_roll=back_roll,
        back_pitch=back_pitch,
        hip_roll=hip_roll,
        hip_pitch=hip_pitch,
        relative_roll=relative_roll,
        relative_pitch=relative_pitch,
        score=score,
        status=status,
        age_ms=0,
    )


def percentile(values, pct):
    # Compute percentiles without adding a NumPy dependency to the dashboard path.
    if not values:
        return 0.0

    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * pct / 100.0
    lower = math.floor(index)
    upper = math.ceil(index)

    # Interpolate between neighboring samples when the percentile lands between them.
    if lower == upper:
        return sorted_values[int(index)]

    lower_weight = upper - index
    upper_weight = index - lower
    return sorted_values[lower] * lower_weight + sorted_values[upper] * upper_weight


def recovery_time_after_peak(samples):
    # Measure how quickly posture returns near neutral after peak deviation.
    if not samples:
        return None

    peak_index = max(range(len(samples)), key=lambda i: samples[i].relative_mag)
    peak_time = samples[peak_index].elapsed_s
    stable_start = None

    # Recovery only counts after the signal stays stable for the configured window.
    for sample in samples[peak_index:]:
        if sample.relative_mag <= STABLE_RECOVERY_DEG:
            if stable_start is None:
                stable_start = sample.elapsed_s

            if sample.elapsed_s - stable_start >= STABLE_RECOVERY_SECONDS:
                return max(0.0, stable_start - peak_time)
        else:
            stable_start = None

    return None


def calculate_trial_metrics(samples, threshold_deg):
    # Convert trial samples into objective control and stability metrics.
    if not samples:
        return TrialMetrics()

    duration = samples[-1].elapsed_s
    magnitudes = [sample.relative_mag for sample in samples]
    rms = math.sqrt(sum(value * value for value in magnitudes) / len(magnitudes))
    p95 = percentile(magnitudes, 95)
    peak = max(magnitudes)
    outside_seconds = 0.0
    path = 0.0

    # Walk adjacent samples to measure time outside threshold and total motion path.
    for previous, current in zip(samples, samples[1:]):
        dt = max(0.0, current.elapsed_s - previous.elapsed_s)

        if current.relative_mag > threshold_deg:
            outside_seconds += dt

        path += math.hypot(
            current.relative_roll - previous.relative_roll,
            current.relative_pitch - previous.relative_pitch,
        )

    outside_pct = (outside_seconds / duration * 100.0) if duration > 0 else 0.0
    velocity = (path / duration) if duration > 0 else 0.0

    # Return one object so UI display and CSV writing use the exact same values.
    return TrialMetrics(
        duration_s=duration,
        sample_count=len(samples),
        rms_deg=rms,
        p95_deg=p95,
        peak_deg=peak,
        outside_pct=outside_pct,
        path_deg=path,
        velocity_deg_s=velocity,
        recovery_s=recovery_time_after_peak(samples),
    )


def append_trial_csv(task, side, threshold_deg, metrics):
    # Persist mock trial results in the same shape as live trial exports.
    fieldnames = [
        "timestamp",
        "task",
        "side",
        "threshold_deg",
        "duration_s",
        "sample_count",
        "rms_deg",
        "p95_deg",
        "peak_deg",
        "outside_pct",
        "path_deg",
        "velocity_deg_s",
        "recovery_s",
    ]
    file_exists = TRIAL_LOG_PATH.exists()

    # Write the header only once so repeated mock trials append cleanly.
    with TRIAL_LOG_PATH.open("a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "task": task,
                "side": side,
                "threshold_deg": f"{threshold_deg:.1f}",
                "duration_s": f"{metrics.duration_s:.3f}",
                "sample_count": metrics.sample_count,
                "rms_deg": f"{metrics.rms_deg:.3f}",
                "p95_deg": f"{metrics.p95_deg:.3f}",
                "peak_deg": f"{metrics.peak_deg:.3f}",
                "outside_pct": f"{metrics.outside_pct:.3f}",
                "path_deg": f"{metrics.path_deg:.3f}",
                "velocity_deg_s": f"{metrics.velocity_deg_s:.3f}",
                "recovery_s": "" if metrics.recovery_s is None else f"{metrics.recovery_s:.3f}",
            }
        )


class MetricCard(QFrame):
    # Compact card for one large numeric dashboard value.
    def __init__(self, title, unit="deg"):
        super().__init__()
        self.unit = unit
        self.setObjectName("metricCard")
        self.setMinimumHeight(104)

        # A two-column grid keeps the value aligned with its unit label.
        layout = QGridLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("metricTitle")

        self.value_label = QLabel("0.0")
        self.value_label.setObjectName("metricValue")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.unit_label = QLabel(unit)
        self.unit_label.setObjectName("metricUnit")
        self.unit_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.unit_label.setMinimumWidth(34)

        layout.addWidget(self.title_label, 0, 0, 1, 2)
        layout.addWidget(self.value_label, 1, 0)
        layout.addWidget(self.unit_label, 1, 1)
        layout.setColumnStretch(0, 1)

    def set_value(self, value):
        # Keep live numeric formatting consistent across cards.
        self.value_label.setText(f"{value:.1f}")


class MiniMetric(QFrame):
    # Small tile used for assessment summary metrics.
    def __init__(self, title, value="--"):
        super().__init__()
        self.setObjectName("miniMetric")
        self.setMinimumSize(112, 42)

        # Compact spacing lets all trial metrics fit in the assessment panel.
        layout = QGridLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setVerticalSpacing(1)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("miniTitle")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("miniValue")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        layout.addWidget(self.title_label, 0, 0)
        layout.addWidget(self.value_label, 1, 0)
        layout.setColumnStretch(0, 1)

    def set_text(self, value):
        # Accept preformatted values because trial metrics use mixed units.
        self.value_label.setText(value)


class LeanGauge(QWidget):
    # Circular two-axis indicator for relative side and forward lean.
    def __init__(self):
        super().__init__()
        self._side = 0.0
        self._forward = 0.0
        self.setMinimumHeight(240)

    def set_pose(self, side, forward):
        # Clamp marker position so it always remains inside the gauge.
        self._side = max(-DISPLAY_RANGE_DEG, min(DISPLAY_RANGE_DEG, side))
        self._forward = max(-DISPLAY_RANGE_DEG, min(DISPLAY_RANGE_DEG, forward))
        self.update()

    def paintEvent(self, _event):
        # Draw the gauge directly so mock playback stays lightweight.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect().adjusted(18, 16, -18, -16)
        center = rect.center()
        radius = min(rect.width(), rect.height()) / 2

        # The circular background makes the marker position easy to read at a glance.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#111827"))
        painter.drawEllipse(center, radius, radius)

        # Reference rings make movement magnitude easier to judge.
        painter.setPen(QPen(QColor("#263244"), 1))
        for scale in (0.33, 0.66, 1.0):
            r = radius * scale
            painter.drawEllipse(center, r, r)

        # Center axes show side lean and forward lean directions.
        painter.setPen(QPen(QColor("#3a465a"), 1))
        painter.drawLine(center.x() - radius, center.y(), center.x() + radius, center.y())
        painter.drawLine(center.x(), center.y() - radius, center.x(), center.y() + radius)

        # Map degrees into gauge coordinates.
        x = center.x() + (self._side / DISPLAY_RANGE_DEG) * radius
        y = center.y() - (self._forward / DISPLAY_RANGE_DEG) * radius

        color = status_color(abs(self._side) + abs(self._forward))
        painter.setBrush(QColor(color))
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawEllipse(int(x - 10), int(y - 10), 20, 20)

        # Axis labels are drawn into the widget so no extra Qt labels are needed.
        painter.setPen(QPen(QColor("#94a3b8"), 1))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(rect.adjusted(0, 0, 0, -6), Qt.AlignBottom | Qt.AlignHCenter, "side lean")
        painter.save()
        painter.translate(rect.left() + 8, center.y())
        painter.rotate(-90)
        painter.drawText(-70, 0, "forward lean")
        painter.restore()


class BarMeter(QWidget):
    # Horizontal signed bar for individual angle channels.
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.value = 0.0
        self.setMinimumHeight(36)

    def set_value(self, value):
        # Clamp displayed values to the configured dashboard range.
        self.value = max(-DISPLAY_RANGE_DEG, min(DISPLAY_RANGE_DEG, value))
        self.update()

    def paintEvent(self, _event):
        # Render a compact zero-centered bar without plotting overhead.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        label_width = 158
        value_width = 76
        rect = self.rect().adjusted(label_width, 9, -value_width, -9)
        center_x = rect.left() + rect.width() / 2
        fill_width = abs(self.value) / DISPLAY_RANGE_DEG * (rect.width() / 2)

        # The background bar stays fixed while only the colored fill changes.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#111827"))
        painter.drawRoundedRect(rect, 5, 5)

        # Fill right for positive values and left for negative values.
        painter.setBrush(QColor(status_color(abs(self.value))))
        if self.value >= 0:
            fill_rect = rect.adjusted(int(rect.width() / 2), 0, 0, 0)
            fill_rect.setWidth(int(fill_width))
        else:
            fill_rect = rect.adjusted(0, 0, -int(rect.width() / 2), 0)
            fill_rect.setLeft(int(center_x - fill_width))

        painter.drawRoundedRect(fill_rect, 5, 5)
        painter.setPen(QPen(QColor("#526075"), 1))
        painter.drawLine(int(center_x), rect.top(), int(center_x), rect.bottom())

        # The left label and right value keep diagnostic channels scannable.
        painter.setPen(QColor("#e5e7eb"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(0, 0, label_width - 10, self.height(), Qt.AlignLeft | Qt.AlignVCenter, self.label)

        painter.setPen(QColor("#cbd5e1"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.drawText(
            self.rect().adjusted(0, 0, -14, 0),
            Qt.AlignRight | Qt.AlignVCenter,
            f"{self.value:+.1f}",
        )


class ScoreRing(QWidget):
    # Circular summary indicator for the total compensation score.
    def __init__(self):
        super().__init__()
        self._score = 0.0
        self.setMinimumSize(140, 140)

    def set_score(self, score):
        # Store score and schedule a repaint on the next Qt frame.
        self._score = score
        self.update()

    def paintEvent(self, _event):
        # Draw the score ring directly for smooth real-time updates.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect().adjusted(14, 14, -14, -14)
        score_clamped = min(24.0, self._score)

        # Draw the inactive ring background.
        painter.setPen(QPen(QColor("#172033"), 12, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, 90 * 16, -360 * 16)

        # Draw the active arc using the same status color scale.
        painter.setPen(QPen(QColor(status_color(self._score)), 12, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, 90 * 16, int(-360 * 16 * (score_clamped / 24.0)))

        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 26, QFont.Bold))
        painter.drawText(rect, Qt.AlignCenter, f"{self._score:.0f}")

        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(rect.adjusted(0, 54, 0, 0), Qt.AlignCenter, "score")


class StatusPill(QLabel):
    # Colored label that summarizes the current compensation state.
    def __init__(self):
        super().__init__("MOCKING")
        self.setAlignment(Qt.AlignCenter)
        self.setObjectName("statusPill")

    def set_status(self, status, score):
        # Update both text and color whenever the score band changes.
        self.setText(status)
        self.setStyleSheet(
            f"""
            QLabel#statusPill {{
                background: {status_color(score)};
                color: #07111f;
                border-radius: 14px;
                padding: 6px 14px;
                font: 800 12px "Segoe UI";
            }}
            """
        )


class Dashboard(QMainWindow):
    # Main Qt window for the mock live monitor and assessment workflow.
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroCore Live Brace Monitor - Mock")
        self.resize(1180, 700)
        self.setMinimumSize(980, 620)
        # Trial state lives on the window so the timer can update it every frame.
        self.trial_active = False
        self.trial_start_time = 0.0
        self.trial_samples = []
        self.side_results = {}
        # The event filter lets Space reset mock motion even when a child widget has focus.
        QApplication.instance().installEventFilter(self)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        # Use a dense grid so the mock dashboard matches the live monitor layout.
        layout = QGridLayout(root)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(10)

        title = QLabel("NeuroCore Live Brace Monitor")
        title.setObjectName("title")

        self.status = StatusPill()
        self.age_label = QLabel("mock data")
        self.age_label.setObjectName("ageLabel")
        self.age_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        layout.addWidget(title, 0, 0, 1, 2)
        layout.addWidget(self.status, 0, 2)
        layout.addWidget(self.age_label, 0, 3)

        self.gauge = LeanGauge()
        layout.addWidget(self.gauge, 1, 0, 5, 2)

        self.score_ring = ScoreRing()
        layout.addWidget(self.score_ring, 1, 2, 2, 2)

        self.relative_side = MetricCard("Relative side lean")
        self.relative_forward = MetricCard("Relative forward lean")
        layout.addWidget(self.relative_side, 3, 2)
        layout.addWidget(self.relative_forward, 3, 3)

        # The assessment window is separate so trial controls do not crowd the live view.
        self.assessment_button = QPushButton("Open Assessment Trial")
        self.assessment_button.setObjectName("secondaryButton")
        self.assessment_button.clicked.connect(self.show_assessment_window)
        layout.addWidget(self.assessment_button, 5, 2, 1, 2)

        self.assessment_window = self.create_assessment_window()

        # Individual channel meters mirror the live diagnostic bars.
        self.meters = [
            BarMeter("Back side lean"),
            BarMeter("Hip side tilt"),
            BarMeter("Relative side lean"),
            BarMeter("Back forward lean"),
            BarMeter("Hip forward tilt"),
            BarMeter("Relative forward lean"),
        ]

        for index, meter in enumerate(self.meters):
            layout.addWidget(meter, 6 + index, 0, 1, 4)

        layout.setColumnStretch(0, 2)
        layout.setColumnStretch(1, 2)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(3, 1)
        layout.setColumnMinimumWidth(2, 260)
        layout.setColumnMinimumWidth(3, 260)
        layout.setRowStretch(5, 1)

        # The Qt timer drives mock data playback without blocking the UI.
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(UPDATE_MS)

    def create_assessment_window(self):
        # Keep assessment controls separate so the main dashboard stays readable.
        window = QWidget(self, Qt.Window)
        window.setObjectName("assessmentRoot")
        window.setWindowTitle("NeuroCore Assessment Trial - Mock")
        window.resize(760, 320)
        window.setMinimumSize(700, 300)

        layout = QGridLayout(window)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.addWidget(self.create_assessment_panel(), 0, 0)

        return window

    def show_assessment_window(self):
        # Reuse the same trial window each time it is opened.
        self.assessment_window.show()
        self.assessment_window.raise_()
        self.assessment_window.activateWindow()

    def run_calibration(self):
        # In mock mode, Space restarts the simulated motion instead of calibrating sensors.
        reset_mock_motion()
        self.status.setText("RESET MOCK")

    def keyPressEvent(self, event):
        # Space resets the mock motion cycle from the main window.
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.run_calibration()
            return

        super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        # Catch Space before focused buttons can treat it as a click.
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.run_calibration()
            return True

        return super().eventFilter(watched, event)

    def create_assessment_panel(self):
        # Build task controls and metric tiles for standardized exercise trials.
        panel = QFrame()
        panel.setObjectName("assessmentPanel")
        panel.setMinimumHeight(260)

        layout = QGridLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(8)

        # Dropdowns drive the threshold label and optional asymmetry comparison.
        title = QLabel("Assessment Trial")
        title.setObjectName("panelTitle")

        self.task_select = QComboBox()
        self.task_select.addItems(list(TASK_THRESHOLDS))
        self.task_select.currentTextChanged.connect(lambda _text: self.update_assessment_context())
        self.task_select.setMinimumWidth(250)

        self.side_select = QComboBox()
        self.side_select.addItems(SIDE_OPTIONS)
        self.side_select.currentTextChanged.connect(lambda _text: self.update_asymmetry_display())
        self.side_select.setMinimumWidth(126)

        self.threshold_label = QLabel()
        self.threshold_label.setObjectName("thresholdLabel")
        self.threshold_label.setMinimumWidth(58)

        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_trial)
        self.stop_button.clicked.connect(self.stop_trial)

        # Trial state gives immediate feedback while recording and after saving.
        self.trial_state_label = QLabel("ready")
        self.trial_state_label.setObjectName("trialState")
        self.trial_state_label.setMinimumWidth(190)

        self.trial_rms_metric = MiniMetric("RMS", "--")
        self.trial_p95_metric = MiniMetric("P95", "--")
        self.trial_peak_metric = MiniMetric("Peak", "--")
        self.trial_outside_metric = MiniMetric("Outside", "--")
        self.trial_velocity_metric = MiniMetric("Velocity", "--")
        self.trial_recovery_metric = MiniMetric("Recovery", "--")
        self.trial_asymmetry_metric = MiniMetric("Asymmetry", "--")
        self.trial_samples_metric = MiniMetric("Samples", "0")

        layout.addWidget(title, 0, 0, 1, 4)
        layout.addWidget(self.task_select, 1, 0, 1, 2)
        layout.addWidget(self.side_select, 1, 2)
        layout.addWidget(self.threshold_label, 1, 3)
        layout.addWidget(self.start_button, 2, 0)
        layout.addWidget(self.stop_button, 2, 1)
        layout.addWidget(self.trial_state_label, 2, 2, 1, 2)

        metrics = [
            self.trial_rms_metric,
            self.trial_p95_metric,
            self.trial_peak_metric,
            self.trial_outside_metric,
            self.trial_velocity_metric,
            self.trial_recovery_metric,
            self.trial_asymmetry_metric,
            self.trial_samples_metric,
        ]

        # Place metrics in two rows of four so the panel stays compact.
        for index, metric in enumerate(metrics):
            layout.addWidget(metric, 3 + index // 4, index % 4)

        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(3, 1)

        self.update_assessment_context()
        return panel

    def current_task(self):
        # Return the currently selected standardized assessment task.
        return self.task_select.currentText()

    def current_side(self):
        # Return the selected side for unilateral tasks.
        return self.side_select.currentText()

    def current_threshold(self):
        # Look up the task-specific compensation threshold in degrees.
        return TASK_THRESHOLDS.get(self.current_task(), 8.0)

    def update_assessment_context(self):
        # Refresh threshold and asymmetry text when the selected task changes.
        self.threshold_label.setText(f"{self.current_threshold():.0f} deg")
        self.update_asymmetry_display()

    def reset_trial_display(self):
        # Clear metric tiles before a new assessment recording starts.
        self.trial_rms_metric.set_text("--")
        self.trial_p95_metric.set_text("--")
        self.trial_peak_metric.set_text("--")
        self.trial_outside_metric.set_text("--")
        self.trial_velocity_metric.set_text("--")
        self.trial_recovery_metric.set_text("--")
        self.trial_asymmetry_metric.set_text("--")
        self.trial_samples_metric.set_text("0")

    def start_trial(self):
        # Begin collecting relative trunk-over-pelvis samples for one mock trial.
        self.trial_active = True
        self.trial_start_time = time.time()
        self.trial_samples = []
        # Lock task controls during recording so the saved row has one clear context.
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.task_select.setEnabled(False)
        self.side_select.setEnabled(False)
        self.reset_trial_display()
        self.trial_state_label.setText("recording")

    def stop_trial(self):
        # Stop recording, compute final metrics, and save the mock trial to CSV.
        if not self.trial_active:
            return

        self.trial_active = False
        metrics = calculate_trial_metrics(self.trial_samples, self.current_threshold())
        task = self.current_task()
        side = self.current_side()

        # Cache side-specific results in memory for immediate asymmetry feedback.
        self.side_results[(task, side)] = metrics
        self.update_trial_display(metrics)
        self.update_asymmetry_display()
        append_trial_csv(task, side, self.current_threshold(), metrics)

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.task_select.setEnabled(True)
        self.side_select.setEnabled(True)
        self.trial_state_label.setText("saved mock CSV")
        self.trial_state_label.setToolTip(str(TRIAL_LOG_PATH))

    def record_trial_sample(self, pose):
        # Add the current pose to the active trial and refresh live metrics.
        elapsed = time.time() - self.trial_start_time
        relative_mag = math.hypot(pose.relative_roll, pose.relative_pitch)

        # Store raw sample values first, then derive the live trial summary from them.
        self.trial_samples.append(
            TrialSample(
                elapsed_s=elapsed,
                relative_roll=pose.relative_roll,
                relative_pitch=pose.relative_pitch,
                relative_mag=relative_mag,
                score=pose.score,
            )
        )

        metrics = calculate_trial_metrics(self.trial_samples, self.current_threshold())
        self.update_trial_display(metrics)
        self.trial_state_label.setText(f"recording {metrics.duration_s:.1f}s")

    def update_trial_display(self, metrics):
        # Show trial metrics using the same units that are written to CSV.
        recovery = "--" if metrics.recovery_s is None else f"{metrics.recovery_s:.1f}s"
        self.trial_rms_metric.set_text(f"{metrics.rms_deg:.1f} deg")
        self.trial_p95_metric.set_text(f"{metrics.p95_deg:.1f} deg")
        self.trial_peak_metric.set_text(f"{metrics.peak_deg:.1f} deg")
        self.trial_outside_metric.set_text(f"{metrics.outside_pct:.0f}%")
        self.trial_velocity_metric.set_text(f"{metrics.velocity_deg_s:.1f} deg/s")
        self.trial_recovery_metric.set_text(recovery)
        self.trial_samples_metric.set_text(str(metrics.sample_count))

    def update_asymmetry_display(self):
        # Compare left and right RMS values after both sides are recorded.
        task = self.current_task()
        left = self.side_results.get((task, "Left"))
        right = self.side_results.get((task, "Right"))

        if left and right:
            asymmetry = abs(left.rms_deg - right.rms_deg)
            self.trial_asymmetry_metric.set_text(f"{asymmetry:.1f} deg")
        else:
            self.trial_asymmetry_metric.set_text("--")

    def refresh(self):
        # Pull the newest mock pose and push values into each dashboard widget.
        pose = compute_pose()
        # Meter order follows the labels created in __init__.
        values = [
            pose.back_roll,
            pose.hip_roll,
            pose.relative_roll,
            pose.back_pitch,
            pose.hip_pitch,
            pose.relative_pitch,
        ]

        for meter, value in zip(self.meters, values):
            meter.set_value(value)

        self.gauge.set_pose(pose.relative_roll, pose.relative_pitch)
        self.score_ring.set_score(pose.score)
        self.relative_side.set_value(pose.relative_roll)
        self.relative_forward.set_value(pose.relative_pitch)
        self.status.set_status(pose.status, pose.score)
        # Mock mode has no packet age, so this label stays fixed.
        self.age_label.setText("mock data")

        if self.trial_active:
            self.record_trial_sample(pose)


def status_color(score):
    # Shared color scale for good, warning, and feedback states.
    if score < 8:
        return "#22c55e"
    if score < 15:
        return "#facc15"
    return "#fb7185"


def set_style(app):
    # Central stylesheet keeps visual separate from widget logic.
    app.setStyleSheet(
        """
        QWidget#root {
            background: #0b1020;
            color: #e5e7eb;
        }

        QWidget#assessmentRoot {
            background: #0b1020;
            color: #e5e7eb;
        }

        QLabel#title {
            color: #f8fafc;
            font: 800 20px "Segoe UI";
        }

        QLabel#ageLabel {
            color: #94a3b8;
            font: 600 11px "Segoe UI";
        }

        QFrame#metricCard {
            background: #111827;
            border: 1px solid #253044;
            border-radius: 8px;
        }

        QFrame#assessmentPanel {
            background: #111827;
            border: 1px solid #253044;
            border-radius: 8px;
        }

        QFrame#miniMetric {
            background: #0f172a;
            border: 1px solid #263244;
            border-radius: 6px;
        }

        QLabel#metricTitle {
            color: #94a3b8;
            font: 600 11px "Segoe UI";
        }

        QLabel#metricValue {
            color: #f8fafc;
            font: 800 28px "Segoe UI";
        }

        QLabel#metricUnit {
            color: #64748b;
            font: 700 11px "Segoe UI";
        }

        QLabel#panelTitle {
            color: #f8fafc;
            font: 800 13px "Segoe UI";
        }

        QLabel#miniTitle {
            color: #94a3b8;
            font: 600 9px "Segoe UI";
        }

        QLabel#miniValue {
            color: #f8fafc;
            font: 800 12px "Segoe UI";
        }

        QLabel#thresholdLabel,
        QLabel#trialState {
            color: #cbd5e1;
            font: 700 10px "Segoe UI";
        }

        QComboBox {
            background: #0f172a;
            color: #e5e7eb;
            border: 1px solid #263244;
            border-radius: 6px;
            padding: 5px 8px;
            font: 600 10px "Segoe UI";
        }

        QPushButton {
            background: #2563eb;
            color: #f8fafc;
            border: 0;
            border-radius: 6px;
            padding: 6px 10px;
            font: 800 10px "Segoe UI";
        }

        QPushButton:disabled {
            background: #334155;
            color: #94a3b8;
        }

        QPushButton#secondaryButton {
            background: #172033;
            color: #cbd5e1;
            border: 1px solid #263244;
        }

        QPushButton#secondaryButton:hover {
            background: #1e293b;
        }
        """
    )


def main():
    # Start the mock Qt application without opening any serial hardware.
    app = QApplication(sys.argv)
    set_style(app)
    reset_mock_motion()

    dashboard = Dashboard()
    dashboard.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
