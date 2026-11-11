import sys
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

from PyQt6.QtCore import Qt, QPointF, pyqtSignal
from PyQt6.QtGui import QPainter, QPen, QColor
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QPushButton,
    QFileDialog,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QMessageBox,
)


# ============================================================
# Configuration
# ============================================================

CANVAS_WIDTH = 600
CANVAS_HEIGHT = 600

EPS = 1e-7


# ============================================================
# Geometry data structures
# ============================================================

@dataclass(frozen=True, order=True)
class Point:
    x: float
    y: float


@dataclass
class Segment:
    start: Point
    end: Point


@dataclass
class Diagram:
    """
    cells:
        key   = generator/site
        value = polygon representing this site's Voronoi cell
    """
    sites: List[Point]
    cells: Dict[Point, List[Point]]


@dataclass
class MergeStep:
    left: Diagram
    right: Diagram
    merged: Diagram


@dataclass
class StepEvent:
    """One visual action performed by the Step-by-Step button."""
    kind: str
    point: Optional[Point] = None
    diagram: Optional[Diagram] = None
    left: Optional[Diagram] = None
    right: Optional[Diagram] = None
    merged: Optional[Diagram] = None


# ============================================================
# Basic geometry
# ============================================================

def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def almost_equal(a: float, b: float) -> bool:
    return abs(a - b) < EPS


def same_point(a: Point, b: Point) -> bool:
    return almost_equal(a.x, b.x) and almost_equal(a.y, b.y)


def normalize_point(p: Point) -> Point:
    return Point(
        max(0.0, min(CANVAS_WIDTH, p.x)),
        max(0.0, min(CANVAS_HEIGHT, p.y)),
    )


def initial_canvas_polygon() -> List[Point]:
    return [
        Point(0, 0),
        Point(CANVAS_WIDTH, 0),
        Point(CANVAS_WIDTH, CANVAS_HEIGHT),
        Point(0, CANVAS_HEIGHT),
    ]


# ============================================================
# Half-plane clipping
#
# Keep positions X such that:
#
#       distance(X, site) <= distance(X, other)
#
# Expand:
#
#       (Xx-site.x)^2 + (Xy-site.y)^2
#            <=
#       (Xx-other.x)^2 + (Xy-other.y)^2
#
# Simplification gives:
#
# 2(other.x-site.x)Xx + 2(other.y-site.y)Xy
#      <= other.x² + other.y² - site.x² - site.y²
# ============================================================

def half_plane_value(
    p: Point,
    a: float,
    b: float,
    c: float
) -> float:
    return a * p.x + b * p.y - c


def line_intersection_halfplane_boundary(
    p1: Point,
    p2: Point,
    a: float,
    b: float,
    c: float
) -> Point:

    v1 = half_plane_value(p1, a, b, c)
    v2 = half_plane_value(p2, a, b, c)

    denominator = v1 - v2

    if abs(denominator) < EPS:
        return p1

    t = v1 / denominator

    x = p1.x + t * (p2.x - p1.x)
    y = p1.y + t * (p2.y - p1.y)

    return normalize_point(Point(x, y))


def clip_polygon_by_site(
    polygon: List[Point],
    site: Point,
    other: Point
) -> List[Point]:

    if not polygon:
        return []

    # Duplicate generator
    if same_point(site, other):
        return polygon

    a = 2.0 * (other.x - site.x)
    b = 2.0 * (other.y - site.y)

    c = (
        other.x * other.x
        + other.y * other.y
        - site.x * site.x
        - site.y * site.y
    )

    result = []

    n = len(polygon)

    for i in range(n):

        current = polygon[i]
        nxt = polygon[(i + 1) % n]

        current_value = half_plane_value(current, a, b, c)
        next_value = half_plane_value(nxt, a, b, c)

        current_inside = current_value <= EPS
        next_inside = next_value <= EPS

        # inside -> inside
        if current_inside and next_inside:
            result.append(nxt)

        # inside -> outside
        elif current_inside and not next_inside:
            intersection = line_intersection_halfplane_boundary(
                current,
                nxt,
                a,
                b,
                c
            )

            result.append(intersection)

        # outside -> inside
        elif not current_inside and next_inside:
            intersection = line_intersection_halfplane_boundary(
                current,
                nxt,
                a,
                b,
                c
            )

            result.append(intersection)
            result.append(nxt)

    return remove_duplicate_polygon_points(result)


def remove_duplicate_polygon_points(
    polygon: List[Point]
) -> List[Point]:

    if not polygon:
        return []

    result = []

    for p in polygon:

        if not result or not same_point(result[-1], p):
            result.append(p)

    if (
        len(result) >= 2
        and same_point(result[0], result[-1])
    ):
        result.pop()

    return result


# ============================================================
# Base diagram
# ============================================================

def make_single_site_diagram(site: Point) -> Diagram:

    return Diagram(
        sites=[site],
        cells={
            site: initial_canvas_polygon()
        }
    )


# ============================================================
# Divide-and-Conquer merge
#
# Important:
#
# left diagram already guarantees:
#     p <= every other left generator
#
# During merge we only need to additionally impose:
#     p <= every right generator
#
# Same logic for right cells.
# ============================================================

def merge_diagrams(
    left: Diagram,
    right: Diagram
) -> Diagram:

    result_cells: Dict[Point, List[Point]] = {}

    # --------------------------------------------------------
    # Clip LEFT Voronoi cells using generators from RIGHT
    # --------------------------------------------------------

    for site in left.sites:

        polygon = list(left.cells[site])

        for other in right.sites:

            polygon = clip_polygon_by_site(
                polygon,
                site,
                other
            )

            if not polygon:
                break

        if polygon:
            result_cells[site] = polygon

    # --------------------------------------------------------
    # Clip RIGHT Voronoi cells using generators from LEFT
    # --------------------------------------------------------

    for site in right.sites:

        polygon = list(right.cells[site])

        for other in left.sites:

            polygon = clip_polygon_by_site(
                polygon,
                site,
                other
            )

            if not polygon:
                break

        if polygon:
            result_cells[site] = polygon

    sites = sorted(
        set(left.sites + right.sites),
        key=lambda p: (p.x, p.y)
    )

    return Diagram(
        sites=sites,
        cells=result_cells
    )


# ============================================================
# Divide-and-Conquer recursion
# ============================================================

def divide_and_conquer(
    points: List[Point],
    steps: List[MergeStep]
) -> Diagram:

    points = sorted(
        points,
        key=lambda p: (p.x, p.y)
    )

    n = len(points)

    # Base case
    if n == 1:
        return make_single_site_diagram(points[0])

    # For odd-sized inputs, assign the extra site to the left side.
    # This makes 3 sites split as [P1, P2] | [P3].
    mid = (n + 1) // 2

    left_points = points[:mid]
    right_points = points[mid:]

    left_diagram = divide_and_conquer(
        left_points,
        steps
    )

    right_diagram = divide_and_conquer(
        right_points,
        steps
    )

    merged = merge_diagrams(
        left_diagram,
        right_diagram
    )

    steps.append(
        MergeStep(
            left=left_diagram,
            right=right_diagram,
            merged=merged
        )
    )

    return merged


def compute_voronoi(points: List[Point]):
    """
    Remove duplicate points and run D&C.
    """

    unique = []

    seen = set()

    for p in points:

        key = (
            round(p.x, 8),
            round(p.y, 8)
        )

        if key not in seen:
            seen.add(key)
            unique.append(p)

    unique.sort(
        key=lambda p: (p.x, p.y)
    )

    if not unique:
        return None, []

    steps: List[MergeStep] = []

    result = divide_and_conquer(
        unique,
        steps
    )

    return result, steps


def build_step_events(
    points: List[Point]
) -> Tuple[Optional[Diagram], List[StepEvent]]:
    """Build playback events in the algorithm's recursive order."""

    unique = []
    seen = set()

    for p in points:
        key = (
            round(p.x, 8),
            round(p.y, 8)
        )

        if key not in seen:
            seen.add(key)
            unique.append(p)

    unique.sort(
        key=lambda p: (p.x, p.y)
    )

    if not unique:
        return None, []

    events: List[StepEvent] = []

    def solve_recursive(
        recursive_points: List[Point]
    ) -> Diagram:
        """Mirror D&C and record one event per button press."""

        recursive_points = sorted(
            recursive_points,
            key=lambda p: (p.x, p.y)
        )

        if len(recursive_points) == 1:
            point = recursive_points[0]

            # A site appears when recursion reaches its leaf.
            events.append(
                StepEvent(
                    kind="SHOW_POINT",
                    point=point
                )
            )

            return make_single_site_diagram(point)

        # Step-by-Step must use the same split rule as the real
        # Divide-and-Conquer algorithm: the extra site goes left.
        mid = (len(recursive_points) + 1) // 2

        left = solve_recursive(
            recursive_points[:mid]
        )
        right = solve_recursive(
            recursive_points[mid:]
        )

        merged = merge_diagrams(
            left,
            right
        )

        if len(recursive_points) == 2:
            # A 2-point base case has three visible actions:
            # show P1, show P2, then draw their bisector.
            events.append(
                StepEvent(
                    kind="SOLVE_PAIR",
                    diagram=merged
                )
            )
        else:
            # Pause on both sides before every higher-level merge.
            events.append(
                StepEvent(
                    kind="BEFORE_MERGE",
                    left=left,
                    right=right
                )
            )
            events.append(
                StepEvent(
                    kind="AFTER_MERGE",
                    merged=merged,
                    left=left,
                    right=right
                )
            )

        return merged

    result = solve_recursive(unique)

    return result, events


# ============================================================
# Convert Voronoi cells into edges
# ============================================================

def is_canvas_border_segment(
    a: Point,
    b: Point
) -> bool:

    if (
        almost_equal(a.x, 0)
        and almost_equal(b.x, 0)
    ):
        return True

    if (
        almost_equal(a.x, CANVAS_WIDTH)
        and almost_equal(b.x, CANVAS_WIDTH)
    ):
        return True

    if (
        almost_equal(a.y, 0)
        and almost_equal(b.y, 0)
    ):
        return True

    if (
        almost_equal(a.y, CANVAS_HEIGHT)
        and almost_equal(b.y, CANVAS_HEIGHT)
    ):
        return True

    return False


def canonical_segment(
    a: Point,
    b: Point
) -> Tuple[Point, Point]:

    if (
        a.x < b.x - EPS
        or (
            almost_equal(a.x, b.x)
            and a.y <= b.y
        )
    ):
        return a, b

    return b, a


def segment_key(
    a: Point,
    b: Point
):

    a, b = canonical_segment(a, b)

    return (
        round(a.x, 5),
        round(a.y, 5),
        round(b.x, 5),
        round(b.y, 5),
    )


def diagram_edges(
    diagram: Diagram
) -> List[Segment]:

    if diagram is None:
        return []

    edges = {}

    for polygon in diagram.cells.values():

        if len(polygon) < 2:
            continue

        for i in range(len(polygon)):

            a = polygon[i]
            b = polygon[(i + 1) % len(polygon)]

            if distance(a, b) < EPS:
                continue

            # Canvas boundary is not a Voronoi edge
            if is_canvas_border_segment(a, b):
                continue

            a, b = canonical_segment(a, b)

            key = segment_key(a, b)

            edges[key] = Segment(a, b)

    result = list(edges.values())

    result.sort(
        key=lambda e: (
            e.start.x,
            e.start.y,
            e.end.x,
            e.end.y,
        )
    )

    return result


# ============================================================
# Input parser
# ============================================================

def read_test_file(path: str) -> List[List[Point]]:

    tokens = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            # Remove comments
            if "#" in line:
                line = line.split("#", 1)[0].strip()

            if not line:
                continue

            tokens.extend(line.split())

    datasets = []

    index = 0

    while index < len(tokens):

        try:
            n = int(tokens[index])
        except ValueError:
            break

        index += 1

        if n == 0:
            break

        points = []

        for _ in range(n):

            if index + 1 >= len(tokens):
                break

            x = float(tokens[index])
            y = float(tokens[index + 1])

            index += 2

            points.append(
                Point(x, y)
            )

        datasets.append(points)

    return datasets


# ============================================================
# Result file I/O
# ============================================================

def clean_output_number(value: float):

    rounded = round(value)

    if abs(value - rounded) < 1e-5:
        return int(rounded)

    return round(value, 3)


def save_result_file(
    path: str,
    points: List[Point],
    diagram: Diagram
):

    unique_points = sorted(
        set(points),
        key=lambda p: (
            p.x,
            p.y
        )
    )

    edges = diagram_edges(diagram)

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        # --------------------------------
        # P
        # --------------------------------

        for p in unique_points:

            x = clean_output_number(p.x)
            y = clean_output_number(p.y)

            f.write(
                f"P {x} {y}\n"
            )

        # --------------------------------
        # E
        # --------------------------------

        output_edges = []

        for edge in edges:

            a, b = canonical_segment(
                edge.start,
                edge.end
            )

            output_edges.append(
                (
                    clean_output_number(a.x),
                    clean_output_number(a.y),
                    clean_output_number(b.x),
                    clean_output_number(b.y),
                )
            )

        output_edges.sort(
            key=lambda e: (
                float(e[0]),
                float(e[1]),
                float(e[2]),
                float(e[3])
            )
        )

        for x1, y1, x2, y2 in output_edges:

            f.write(
                f"E {x1} {y1} {x2} {y2}\n"
            )


def read_result_file(path: str):

    points = []
    edges = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if not parts:
                continue

            if parts[0] == "P" and len(parts) >= 3:

                points.append(
                    Point(
                        float(parts[1]),
                        float(parts[2])
                    )
                )

            elif parts[0] == "E" and len(parts) >= 5:

                a = Point(
                    float(parts[1]),
                    float(parts[2])
                )

                b = Point(
                    float(parts[3]),
                    float(parts[4])
                )

                edges.append(
                    Segment(a, b)
                )

    return points, edges


# ============================================================
# Canvas widget
# ============================================================

class VoronoiCanvas(QWidget):

    points_changed = pyqtSignal()

    def __init__(self):
        super().__init__()

        self.setFixedSize(
            CANVAS_WIDTH,
            CANVAS_HEIGHT
        )

        self.setStyleSheet(
            "background-color: white;"
        )

        self.points: List[Point] = []

        self.final_edges: List[Segment] = []

        # Step mode keeps its visible points and completed sub-diagrams
        # separate from the original input and the normal Run result.
        self.step_display_points: Optional[List[Point]] = None
        self.completed_step_edges: List[Segment] = []

        self.left_edges: List[Segment] = []
        self.right_edges: List[Segment] = []

        self.result_file_mode = False

    # --------------------------------------------------------
    # Mouse input
    # --------------------------------------------------------

    def mousePressEvent(self, event):

        if self.result_file_mode:
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        position = event.position()

        point = Point(
            position.x(),
            position.y()
        )

        # Avoid duplicates
        for p in self.points:

            if distance(p, point) < 2:
                return

        self.points.append(point)

        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []
        self.left_edges = []
        self.right_edges = []

        self.points_changed.emit()

        self.update()

    # --------------------------------------------------------
    # Drawing
    # --------------------------------------------------------

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

        # --------------------------------
        # Border
        # --------------------------------

        painter.setPen(
            QPen(
                QColor(150, 150, 150),
                1
            )
        )

        painter.drawRect(
            0,
            0,
            CANVAS_WIDTH - 1,
            CANVAS_HEIGHT - 1
        )

        # --------------------------------
        # LEFT diagram
        # --------------------------------

        painter.setPen(
            QPen(
                QColor(40, 90, 220),
                2
            )
        )

        for edge in self.left_edges:

            painter.drawLine(
                QPointF(
                    edge.start.x,
                    edge.start.y
                ),
                QPointF(
                    edge.end.x,
                    edge.end.y
                )
            )

        # --------------------------------
        # RIGHT diagram
        # --------------------------------

        painter.setPen(
            QPen(
                QColor(220, 50, 50),
                2
            )
        )

        for edge in self.right_edges:

            painter.drawLine(
                QPointF(
                    edge.start.x,
                    edge.start.y
                ),
                QPointF(
                    edge.end.x,
                    edge.end.y
                )
            )

        # --------------------------------
        # FINAL diagram
        # --------------------------------

        painter.setPen(
            QPen(
                QColor(20, 20, 20),
                2
            )
        )

        for edge in self.final_edges:

            painter.drawLine(
                QPointF(
                    edge.start.x,
                    edge.start.y
                ),
                QPointF(
                    edge.end.x,
                    edge.end.y
                )
            )

        # Previously solved recursive subproblems remain visible while
        # recursion moves on to the next subproblem.
        for edge in self.completed_step_edges:

            painter.drawLine(
                QPointF(
                    edge.start.x,
                    edge.start.y
                ),
                QPointF(
                    edge.end.x,
                    edge.end.y
                )
            )

        # --------------------------------
        # Input points
        # --------------------------------

        painter.setPen(
            QPen(
                QColor(0, 0, 0),
                1
            )
        )

        painter.setBrush(
            QColor(0, 0, 0)
        )

        radius = 4

        points_to_draw = (
            self.step_display_points
            if self.step_display_points is not None
            else self.points
        )

        for point in points_to_draw:

            painter.drawEllipse(
                QPointF(
                    point.x,
                    point.y
                ),
                radius,
                radius
            )

    def clear_all(self):

        self.points = []

        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []
        self.left_edges = []
        self.right_edges = []

        self.result_file_mode = False

        self.update()


# ============================================================
# Main window
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "Divide-and-Conquer Voronoi Diagram"
        )

        self.canvas = VoronoiCanvas()

        self.datasets: List[List[Point]] = []
        self.dataset_index = -1

        self.current_diagram = None

        self.steps: List[MergeStep] = []

        self.step_events: List[StepEvent] = []
        self.event_index = 0
        self.completed_step_diagrams: Dict[frozenset, Diagram] = {}

        # ====================================================
        # Buttons
        # ====================================================

        self.load_input_button = QPushButton(
            "Load Input"
        )

        self.next_data_button = QPushButton(
            "Next Dataset"
        )

        self.load_result_button = QPushButton(
            "Load Output"
        )

        self.save_button = QPushButton(
            "Save Output"
        )

        self.run_button = QPushButton(
            "Run"
        )

        self.step_button = QPushButton(
            "Step by Step"
        )

        self.clear_button = QPushButton(
            "Clear"
        )

        # ====================================================
        # Status
        # ====================================================

        self.status_label = QLabel(
            "Click canvas to add points."
        )

        # ====================================================
        # Events
        # ====================================================

        self.load_input_button.clicked.connect(
            self.load_input
        )

        self.next_data_button.clicked.connect(
            self.next_dataset
        )

        self.load_result_button.clicked.connect(
            self.load_output
        )

        self.save_button.clicked.connect(
            self.save_output
        )

        self.run_button.clicked.connect(
            self.run_algorithm
        )

        self.step_button.clicked.connect(
            self.step_algorithm
        )

        self.clear_button.clicked.connect(
            self.clear
        )

        self.canvas.points_changed.connect(
            self.input_points_changed
        )

        # ====================================================
        # Layout
        # ====================================================

        button_layout = QHBoxLayout()

        button_layout.addWidget(
            self.load_input_button
        )

        button_layout.addWidget(
            self.next_data_button
        )

        button_layout.addWidget(
            self.load_result_button
        )

        button_layout.addWidget(
            self.save_button
        )

        button_layout.addWidget(
            self.run_button
        )

        button_layout.addWidget(
            self.step_button
        )

        button_layout.addWidget(
            self.clear_button
        )

        layout = QVBoxLayout()

        layout.addLayout(
            button_layout
        )

        layout.addWidget(
            self.canvas
        )

        layout.addWidget(
            self.status_label
        )

        container = QWidget()

        container.setLayout(
            layout
        )

        self.setCentralWidget(
            container
        )

    # ========================================================
    # Algorithm preparation
    # ========================================================

    def prepare_algorithm(self):

        if not self.canvas.points:
            return False

        diagram, steps = compute_voronoi(
            self.canvas.points
        )

        self.current_diagram = diagram
        self.steps = steps

        _, self.step_events = build_step_events(
            self.canvas.points
        )
        self.event_index = 0
        self.completed_step_diagrams = {}

        self.canvas.step_display_points = []
        self.canvas.completed_step_edges = []
        self.canvas.final_edges = []
        self.canvas.left_edges = []
        self.canvas.right_edges = []

        return True

    def reset_step_playback(self):
        """Return the canvas to normal point display and forget playback."""

        self.step_events = []
        self.event_index = 0
        self.completed_step_diagrams = {}

        self.canvas.step_display_points = None
        self.canvas.completed_step_edges = []
        self.canvas.left_edges = []
        self.canvas.right_edges = []

    def refresh_completed_step_edges(
        self,
        excluded_diagrams=None
    ):
        """Combine completed roots without drawing duplicate segments."""

        excluded_keys = {
            frozenset(diagram.sites)
            for diagram in (excluded_diagrams or [])
        }
        edges = {}

        for key, diagram in self.completed_step_diagrams.items():

            if key in excluded_keys:
                continue

            for edge in diagram_edges(diagram):
                edges[segment_key(edge.start, edge.end)] = edge

        self.canvas.completed_step_edges = list(
            edges.values()
        )

    def input_points_changed(self):
        """A mouse-added point invalidates all computed and step state."""

        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            f"Point added. {len(self.canvas.points)} input point(s)."
        )

    # ========================================================
    # Run
    # ========================================================

    def run_algorithm(self):

        if not self.canvas.points:

            QMessageBox.warning(
                self,
                "Warning",
                "No input points."
            )

            return

        self.reset_step_playback()

        diagram, steps = compute_voronoi(
            self.canvas.points
        )

        self.current_diagram = diagram
        self.steps = steps

        self.canvas.final_edges = diagram_edges(
            diagram
        )

        self.canvas.result_file_mode = False

        self.canvas.update()

        self.status_label.setText(
            f"Run completed. "
            f"{len(self.canvas.points)} input points, "
            f"{len(self.canvas.final_edges)} Voronoi edges."
        )

    # ========================================================
    # Step by Step
    # ========================================================

    def step_algorithm(self):

        if not self.canvas.points:

            QMessageBox.warning(
                self,
                "Warning",
                "No input points."
            )

            return

        # Step-by-Step follows the same recursive order as the
        # Divide-and-Conquer algorithm.
        if not self.step_events and self.event_index == 0:

            if not self.prepare_algorithm():
                return

        if self.event_index >= len(self.step_events):

            self.canvas.left_edges = []
            self.canvas.right_edges = []

            self.canvas.update()

            self.status_label.setText(
                "All Step-by-Step events completed."
            )

            return

        event = self.step_events[self.event_index]
        self.event_index += 1

        if event.kind == "SHOW_POINT" and event.point is not None:
            self.canvas.left_edges = []
            self.canvas.right_edges = []
            self.refresh_completed_step_edges()

            if event.point not in self.canvas.step_display_points:
                self.canvas.step_display_points.append(event.point)

            self.status_label.setText(
                f"Step: Show point "
                f"({clean_output_number(event.point.x)}, "
                f"{clean_output_number(event.point.y)})"
            )

        elif event.kind == "SOLVE_PAIR" and event.diagram is not None:
            self.canvas.left_edges = []
            self.canvas.right_edges = []

            key = frozenset(event.diagram.sites)
            self.completed_step_diagrams[key] = event.diagram
            self.refresh_completed_step_edges()

            self.status_label.setText(
                "Step: Solve 2-point base case -> "
                "draw Voronoi bisector"
            )

        elif (
            event.kind == "BEFORE_MERGE"
            and event.left is not None
            and event.right is not None
        ):
            # Child diagrams are temporarily colored instead of also
            # being duplicated in black.
            self.refresh_completed_step_edges(
                [event.left, event.right]
            )
            self.canvas.left_edges = diagram_edges(event.left)
            self.canvas.right_edges = diagram_edges(event.right)

            self.status_label.setText(
                f"Before Merge | Left = {len(event.left.sites)} sites, "
                f"Right = {len(event.right.sites)} sites | "
                "Blue = Left VD, Red = Right VD"
            )

        elif (
            event.kind == "AFTER_MERGE"
            and event.merged is not None
            and event.left is not None
            and event.right is not None
        ):
            self.canvas.left_edges = []
            self.canvas.right_edges = []

            # Replace both completed child roots with their merged root.
            self.completed_step_diagrams.pop(
                frozenset(event.left.sites),
                None
            )
            self.completed_step_diagrams.pop(
                frozenset(event.right.sites),
                None
            )
            self.completed_step_diagrams[
                frozenset(event.merged.sites)
            ] = event.merged
            self.refresh_completed_step_edges()

            self.status_label.setText(
                f"After Merge | {len(event.merged.sites)} sites merged"
            )

        self.canvas.update()

    # ========================================================
    # Load official input file
    # ========================================================

    def load_input(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Voronoi Input",
            "",
            "Input Files (*.in *.txt);;All Files (*)"
        )

        if not path:
            return

        try:

            datasets = read_test_file(path)

        except Exception as e:

            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

            return

        if not datasets:

            QMessageBox.warning(
                self,
                "Warning",
                "No valid dataset was found."
            )

            return

        self.datasets = datasets
        self.dataset_index = 0

        self.show_dataset(
            self.dataset_index
        )

    def show_dataset(self, index):

        if (
            index < 0
            or index >= len(self.datasets)
        ):
            return

        self.canvas.clear_all()

        self.canvas.points = list(
            self.datasets[index]
        )

        self.current_diagram = None

        self.steps = []
        self.reset_step_playback()

        self.canvas.update()

        self.status_label.setText(
            f"Dataset {index + 1}/{len(self.datasets)}: "
            f"{len(self.canvas.points)} point(s)."
        )

    def next_dataset(self):

        if not self.datasets:

            QMessageBox.information(
                self,
                "Info",
                "Load an input file first."
            )

            return

        next_index = self.dataset_index + 1

        if next_index >= len(self.datasets):

            QMessageBox.information(
                self,
                "Finished",
                "All datasets have been processed."
            )

            return

        self.dataset_index = next_index

        self.show_dataset(
            self.dataset_index
        )

    # ========================================================
    # Save result
    # ========================================================

    def save_output(self):

        if self.current_diagram is None:

            QMessageBox.warning(
                self,
                "Warning",
                "Run the algorithm first."
            )

            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Result",
            "voronoi_output.txt",
            "Text Files (*.txt)"
        )

        if not path:
            return

        try:

            save_result_file(
                path,
                self.canvas.points,
                self.current_diagram
            )

        except Exception as e:

            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

            return

        self.status_label.setText(
            f"Output saved: {path}"
        )

    # ========================================================
    # Load previously generated output
    # ========================================================

    def load_output(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Output",
            "",
            "Text Files (*.txt);;All Files (*)"
        )

        if not path:
            return

        try:

            points, edges = read_result_file(
                path
            )

        except Exception as e:

            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

            return

        self.canvas.clear_all()

        self.canvas.points = points
        self.canvas.final_edges = edges

        self.canvas.result_file_mode = True

        self.canvas.update()

        self.current_diagram = None

        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            f"Loaded output: "
            f"{len(points)} point(s), "
            f"{len(edges)} edge(s)."
        )

    # ========================================================
    # Clear
    # ========================================================

    def clear(self):

        self.canvas.clear_all()

        self.datasets = []
        self.dataset_index = -1

        self.current_diagram = None

        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            "Canvas cleared."
        )


# ============================================================
# Main
# ============================================================

def main():

    app = QApplication(
        sys.argv
    )

    window = MainWindow()

    window.show()

    sys.exit(
        app.exec()
    )


if __name__ == "__main__":
    main()
