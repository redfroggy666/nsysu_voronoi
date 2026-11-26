import sys
import math
from fractions import Fraction
from functools import lru_cache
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


CANVAS_WIDTH = 600
CANVAS_HEIGHT = 600

EPS = 1e-7


@dataclass(frozen=True, order=True)
class Point:
    x: float
    y: float


@dataclass
class Segment:
    start: Point
    end: Point


@dataclass(frozen=True)
class VoronoiEdge:
    """Exact bisector q(t) = midpoint + t*direction; None means infinity."""
    site1: Point
    site2: Point
    lo: Optional[Fraction]
    hi: Optional[Fraction]


@dataclass
class Diagram:
    sites: List[Point]  # sorted once at input; all recursive slices remain sorted
    voronoi_edges: List[VoronoiEdge]
    hull: List[Point]


@dataclass
class MergeStep:
    left: Diagram
    right: Diagram
    merged: Diagram
    hyperplane: List[VoronoiEdge]


@dataclass
class StepEvent:
    kind: str
    point: Optional[Point] = None
    left: Optional[Diagram] = None
    right: Optional[Diagram] = None
    merged: Optional[Diagram] = None
    hyperplane: Optional[List[VoronoiEdge]] = None
    left_points: Optional[List[Point]] = None
    right_points: Optional[List[Point]] = None


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def almost_equal(a, b):
    return abs(a - b) < EPS


def same_point(a, b):
    return almost_equal(a.x, b.x) and almost_equal(a.y, b.y)


@lru_cache(maxsize=8192)
def _xy(p):
    # Decimal input / mouse coordinates are represented exactly for topology.
    return Fraction(str(p.x)), Fraction(str(p.y))


def cross(o, a, b):
    ox, oy = _xy(o)
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return (ax-ox)*(by-oy) - (ay-oy)*(bx-ox)


def _chain(sorted_points, keep_collinear=False):
    chain = []
    for p in sorted_points:
        while len(chain) >= 2:
            turn = cross(chain[-2], chain[-1], p)
            if turn > 0 or (keep_collinear and turn == 0):
                break
            chain.pop()
        chain.append(p)
    return chain


def convex_hull(sorted_points):
    """O(n) on already lexicographically sorted, distinct points."""
    if len(sorted_points) <= 2:
        return list(sorted_points)
    upper = _chain(sorted_points)
    lower = _chain(reversed(sorted_points))
    return upper[:-1] + lower[:-1]


def _common_tangents(left_sites, right_sites):
    """Linear monotone-chain support bridges. Retain collinear sites so
    the bridge crosses adjacent sites, rather than skipping an intermediate site.
    Screen y increases downward: forward chain is the upper chain.
    """
    sites = left_sites + right_sites
    left_set = set(left_sites)
    upper = _chain(sites, keep_collinear=True)
    lower = _chain(reversed(sites), keep_collinear=True)
    def bridge(chain):
        for a, b in zip(chain, chain[1:]):
            if (a in left_set) != (b in left_set):
                return (a, b) if a in left_set else (b, a)
        raise RuntimeError('No common tangent found')
    return bridge(upper), bridge(lower)


def make_single_site_diagram(site):
    return Diagram([site], [], [site])


def _bisector(a, b):
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return (ax+bx)/2, (ay+by)/2, ay-by, bx-ax


def perpendicular_bisector_line(a, b):
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return bx-ax, by-ay, (bx*bx+by*by-ax*ax-ay*ay)/2


def _point_at(a, b, t):
    mx, my, dx, dy = _bisector(a, b)
    return mx+t*dx, my+t*dy


def _restrict_interval(a, b, lo, hi, competitors):
    """Intersect an existing bisector interval with nearest-site halfplanes.
    Used only to trim existing child edges against HP generators; it does not
    construct all-site cells or enumerate all generator pairs.
    """
    mx, my, dx, dy = _bisector(a, b)
    ax, ay = _xy(a)
    for s in competitors:
        if s == a or s == b:
            continue
        sx, sy = _xy(s)
        vx, vy = sx-ax, sy-ay
        slope = 2*(vx*dx+vy*dy)
        bound = sx*sx+sy*sy-ax*ax-ay*ay-2*(vx*mx+vy*my)
        if slope == 0:
            if bound < 0:
                return None
        else:
            t = bound/slope
            if slope > 0:
                hi = t if hi is None else min(hi, t)
            else:
                lo = t if lo is None else max(lo, t)
        if lo is not None and hi is not None and lo >= hi:
            return None
    return lo, hi


@dataclass(frozen=True)
class _SweepEdge:
    edge: VoronoiEdge
    lo: Optional[Fraction]
    hi: Optional[Fraction]
    slope: Fraction
    intercept: Fraction

    def u_at(self, v):
        return self.slope*v+self.intercept


def _sweep_delta(sites):
    # A rational rotation (unscaled) breaks equal-x ties without changing
    # the diagram. Every distinct sorted pair then has increasing u.
    delta = Fraction(1)
    for a, b in zip(sites, sites[1:]):
        ax, ay = _xy(a); bx, by = _xy(b)
        if bx > ax and by < ay:
            delta = min(delta, (bx-ax)/(2*(ay-by)))
    return delta


def _sweep_line(a, b, delta):
    mx, my, dx, dy = _bisector(a, b)
    u0, v0 = mx+delta*my, my-delta*mx
    du, dv = dx+delta*dy, dy-delta*dx
    if dv <= 0:
        raise RuntimeError('Non-monotone bisector')
    slope = du/dv
    return v0, dv, slope, u0-slope*v0


class _CellChains:
    """Two v-monotone boundary chains per child cell; persistent cursors."""
    def __init__(self, diagram, delta):
        raw = {p: [[], []] for p in diagram.sites}
        for edge in diagram.voronoi_edges:
            v0, dv, slope, intercept = _sweep_line(edge.site1, edge.site2, delta)
            rec = _SweepEdge(edge, None if edge.lo is None else v0+dv*edge.lo,
                            None if edge.hi is None else v0+dv*edge.hi,
                            slope, intercept)
            # a<b: a is on the lower-u side, b on the higher-u side.
            raw[edge.site1][1].append(rec)
            raw[edge.site2][0].append(rec)
        self.chains = {}
        self.cursor = {}
        for site, sides in raw.items():
            for side, records in enumerate(sides):
                key = site, side
                self.cursor[key] = 0
                if not records:
                    self.chains[key] = []
                    continue
                by_start = {r.lo: r for r in records}
                finite_ends = {r.hi for r in records if r.hi is not None}
                first = next((r for r in records if r.lo is None or r.lo not in finite_ends), None)
                chain = []
                rec = first
                while rec is not None:
                    chain.append(rec)
                    if rec.hi is None:
                        break
                    rec = by_start.get(rec.hi)
                    if len(chain) > len(records):
                        raise RuntimeError('Invalid cell-chain cycle')
                if len(chain) != len(records):
                    raise RuntimeError('Disconnected cell boundary chain')
                self.chains[key] = chain

    def advance(self, key, v):
        chain = self.chains[key]
        i = self.cursor[key]
        if v is not None:
            while i < len(chain) and chain[i].hi is not None and chain[i].hi <= v:
                i += 1
        self.cursor[key] = i
        return chain, i

    def active_edges(self, site, v):
        for side in (0, 1):
            chain, i = self.advance((site, side), v)
            if i < len(chain):
                rec = chain[i]
                if rec.lo is not None and (v is None or rec.lo > v):
                    raise RuntimeError('Active generator is outside its cell')
                yield rec

    def tied_sites(self, site, u, v):
        # At a vertex, walk incident child edges only. Each monotone chain
        # cursor advances at most its length across the entire HP trace.
        seen = {site}
        stack = [site]
        while stack:
            p = stack.pop()
            for side in (0, 1):
                chain, i = self.advance((p, side), v)
                for j in (i-1, i):
                    if not 0 <= j < len(chain):
                        continue
                    rec = chain[j]
                    if ((rec.lo is not None and v < rec.lo) or
                        (rec.hi is not None and v > rec.hi) or rec.u_at(v) != u):
                        continue
                    e = rec.edge
                    q = e.site2 if e.site1 == p else e.site1
                    if q not in seen:
                        seen.add(q)
                        stack.append(q)
        return seen


def _outgoing_pair(tied_left, tied_right, u, v, delta):
    # All tied sites lie on one circle. The outgoing lower bridge is the
    # adjacent cross-set pair on its lower arc. Select its endpoints by
    # angle extrema without sorting; cross products compare angles exactly.
    def vector(p):
        x, y = _xy(p)
        return x+delta*y-u, y-delta*x-v

    def before(a, b, left):
        ax, ay = vector(a); bx, by = vector(b)
        if left: # angle in [0, 2*pi)
            ha = 0 if ay > 0 or (ay == 0 and ax >= 0) else 1
            hb = 0 if by > 0 or (by == 0 and bx >= 0) else 1
        else: # angle in (-pi, pi]
            ha = 0 if ay < 0 or (ay == 0 and ax > 0) else 1
            hb = 0 if by < 0 or (by == 0 and bx > 0) else 1
        if ha != hb:
            return ha < hb
        return ax*by-ay*bx > 0

    left = next(iter(tied_left))
    for p in tied_left:
        if before(p, left, True):
            left = p
    right = next(iter(tied_right))
    for p in tied_right:
        if before(right, p, False):
            right = p
    return left, right


def trace_hyperplane(left, right, upper_tangent, lower_tangent):
    """O(n) HP walk in the arithmetic-operation model.

    The rotated sweep coordinate v strictly increases along every cross
    bisector. Each cell has two monotone boundary chains. We advance their
    persistent cursors only forward, so each child edge is examined/advanced
    a constant number of times amortized over the whole trace. At a hit,
    walk incident edges to handle simultaneous ties and select the next pair.
    No global site scan, sorting, or all-pairs enumeration occurs here.
    """
    delta = _sweep_delta(left.sites+right.sites)
    lc, rc = _CellChains(left, delta), _CellChains(right, delta)
    pair = upper_tangent
    hp = []
    visited = set()
    sweep = None
    start = None
    while True:
        if pair in visited:
            raise RuntimeError('Hyperplane trace repeated a pair')
        visited.add(pair)
        a, b = pair
        v0, dv, slope, intercept = _sweep_line(a, b, delta)
        lo = None if start is None else (start-v0)/dv
        while True:
            active = list(lc.active_edges(a, sweep)) + list(rc.active_edges(b, sweep))
            ends = [r.hi for r in active if r.hi is not None]
            slab_end = min(ends) if ends else None
            hits = []
            for rec in active:
                if slope == rec.slope:
                    continue
                v = (rec.intercept-intercept)/(slope-rec.slope)
                if (sweep is None or v > sweep) and (slab_end is None or v <= slab_end):
                    hits.append(v)
            if hits:
                hit = min(hits)
                hi = (hit-v0)/dv
                hp.append(VoronoiEdge(a, b, lo, hi))
                u = slope*hit+intercept
                pair = _outgoing_pair(lc.tied_sites(a,u,hit), rc.tied_sites(b,u,hit),u,hit,delta)
                start = sweep = hit
                break
            if slab_end is None:
                if pair != lower_tangent:
                    raise RuntimeError('Hyperplane did not reach lower tangent')
                hp.append(VoronoiEdge(a,b,lo,None))
                return hp
            sweep = slab_end


def _trim_diagram_edges(diagram, opposing_sites):
    # Exact interval clipping by HP generators cuts child edges at the merge
    # boundary and keeps the correct side. Worst case O(n^2) for trimming.
    trimmed = []
    for e in diagram.voronoi_edges:
        interval = _restrict_interval(e.site1, e.site2, e.lo, e.hi, opposing_sites)
        if interval is not None:
            trimmed.append(VoronoiEdge(e.site1, e.site2, *interval))
    return trimmed


def trim_left_diagram(diagram, hyperplane):
    # The opposing generators that actually occur on HP are sufficient.
    # For an invalid point in a convex child cell, the segment from its
    # generator to that point crosses HP; the opposing generator at that
    # crossing also beats the child generator beyond the crossing.
    opposing = list(dict.fromkeys(e.site2 for e in hyperplane))
    return _trim_diagram_edges(diagram, opposing)


def trim_right_diagram(diagram, hyperplane):
    opposing = list(dict.fromkeys(e.site1 for e in hyperplane))
    return _trim_diagram_edges(diagram, opposing)


def combine_merged_diagram(left, right, trimmed_left, hyperplane, trimmed_right):
    sites = left.sites + right.sites
    return Diagram(sites, trimmed_left + hyperplane + trimmed_right, convex_hull(sites))


def _merge_stages(left, right):
    # Yield BEFORE computing HP; yield HP BEFORE removing any edges.
    yield StepEvent('BEFORE_MERGE', left=left, right=right)
    upper, lower = _common_tangents(left.sites, right.sites)
    hp = trace_hyperplane(left, right, upper, lower)
    yield StepEvent('SHOW_HP', left=left, right=right, hyperplane=hp)
    trimmed_left = trim_left_diagram(left, hp)
    trimmed_right = trim_right_diagram(right, hp)
    merged = combine_merged_diagram(left, right, trimmed_left, hp, trimmed_right)
    yield StepEvent('AFTER_MERGE', left=left, right=right, merged=merged, hyperplane=hp)
    return merged, hp


def _finish(iterator, events=None):
    while True:
        try:
            event = next(iterator)
        except StopIteration as stop:
            return stop.value
        if events is not None:
            events.append(event)


def merge_diagrams_with_debug(left, right):
    return _finish(_merge_stages(left, right))


def merge_diagrams(left, right):
    return merge_diagrams_with_debug(left, right)[0]


def _sorted_unique(points):
    return sorted(set(points))


def _divide_events(points, steps):
    """Lazy recursive D&C. Every yield is a real execution pause."""
    if len(points) == 1:
        diagram = make_single_site_diagram(points[0])
        yield StepEvent('SHOW_POINT', point=points[0], merged=diagram)
        return diagram
    mid = (len(points)+1)//2
    left_points, right_points = points[:mid], points[mid:]
    yield StepEvent('DIVIDE', left_points=left_points, right_points=right_points)
    left = yield from _divide_events(left_points, steps)
    right = yield from _divide_events(right_points, steps)
    merged, hp = yield from _merge_stages(left, right)
    steps.append(MergeStep(left, right, merged, hp))
    return merged


def divide_and_conquer(points, steps, events=None):
    """Input is sorted and distinct; Run and Step use the same recursion."""
    return _finish(_divide_events(points, steps), events) if points else None


def compute_voronoi(points):
    points = _sorted_unique(points)
    steps = []
    return divide_and_conquer(points, steps), steps


def build_step_events(points):
    # Materialize events for tests or inspection. GUI uses the lazy generator.
    points = _sorted_unique(points)
    events = []
    return divide_and_conquer(points, [], events), events


def canonical_segment(a, b):
    return (a, b) if a <= b else (b, a)


def segment_key(a, b):
    a, b = canonical_segment(a, b)
    return round(a.x, 8), round(a.y, 8), round(b.x, 8), round(b.y, 8)


def visible_edge(edge):
    """Clip exact line/ray/segment only for display/output, never for merging."""
    a, b = edge.site1, edge.site2
    mx, my, dx, dy = _bisector(a, b)
    lo, hi = edge.lo, edge.hi
    for m, d, limit in ((mx, dx, CANVAS_WIDTH), (my, dy, CANVAS_HEIGHT)):
        if d == 0:
            if not 0 <= m <= limit:
                return None
            continue
        t1, t2 = sorted((-m/d, (limit-m)/d))
        lo = t1 if lo is None else max(lo, t1)
        hi = t2 if hi is None else min(hi, t2)
        if lo is not None and hi is not None and lo >= hi:
            return None
    x1, y1 = _point_at(a, b, lo)
    x2, y2 = _point_at(a, b, hi)
    start, end = canonical_segment(Point(float(x1), float(y1)), Point(float(x2), float(y2)))
    return Segment(start, end)


def diagram_edges(diagram):
    if diagram is None:
        return []
    edges = [visible_edge(e) for e in diagram.voronoi_edges]
    return sorted((e for e in edges if e is not None), key=lambda e: (e.start, e.end))


def read_test_file(path):
    tokens = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            tokens.extend(line.split("#", 1)[0].split())
    datasets = []
    i = 0
    while i < len(tokens):
        n = int(tokens[i]); i += 1
        if n == 0:
            if i != len(tokens):
                raise ValueError("Unexpected data after terminating 0.")
            break
        if n < 0 or i + 2*n > len(tokens):
            raise ValueError("Invalid or incomplete dataset.")
        points = []
        for _ in range(n):
            x, y = float(tokens[i]), float(tokens[i+1]); i += 2
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Coordinates must be finite.")
            points.append(Point(x, y))
        datasets.append(points)
    return datasets


def clean_output_number(value: float):
    # 整數座標直接輸出，其餘數值則四捨五入後輸出。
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

        for p in unique_points:

            x = clean_output_number(p.x)
            y = clean_output_number(p.y)

            f.write(
                f"P {x} {y}\n"
            )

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

        # 逐步模式的顯示點與已完成子圖，和原始輸入及一般執行結果分開保存。
        self.step_display_points: Optional[List[Point]] = None
        self.completed_step_edges: List[Segment] = []

        self.left_edges: List[Segment] = []
        self.right_edges: List[Segment] = []
        self.hyperplane_edges: List[Segment] = []
        self.left_points = []
        self.right_points = []
        self.left_hull = []
        self.right_hull = []
        self.merged_hull = []
        self.active_point = None
        self.divide_x = None



        self.result_file_mode = False

    def clear_overlays(self):
        self.left_edges = []
        self.right_edges = []
        self.hyperplane_edges = []
        self.left_points = []
        self.right_points = []
        self.left_hull = []
        self.right_hull = []
        self.merged_hull = []
        self.active_point = None
        self.divide_x = None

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

        # 避免加入重複點
        for p in self.points:

            if distance(p, point) < 2:
                return

        self.points.append(point)

        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []
        self.left_edges = []
        self.right_edges = []
        self.clear_overlays()

        self.points_changed.emit()

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(150, 150, 150), 1))
        painter.drawRect(0, 0, CANVAS_WIDTH-1, CANVAS_HEIGHT-1)
        blue, red = QColor(40, 90, 220), QColor(220, 50, 50)
        green, purple = QColor(0, 155, 75), QColor(145, 45, 170)
        black, gray = QColor(20, 20, 20), QColor(165, 165, 165)

        def line(a, b):
            painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))

        def edges(items, color, width=2):
            painter.setPen(QPen(color, width))
            for e in items:
                line(e.start, e.end)

        def hull(items, color):
            pen = QPen(color, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(items) == 1:
                p = items[0]
                painter.drawEllipse(QPointF(p.x, p.y), 9, 9)
            elif len(items) == 2:
                line(*items)
            elif len(items) > 2:
                for a, b in zip(items, items[1:] + items[:1]):
                    line(a, b)

        if self.divide_x is not None:
            painter.setPen(QPen(gray, 1, Qt.PenStyle.DashLine))
            line(Point(self.divide_x, 0), Point(self.divide_x, CANVAS_HEIGHT))
        edges(self.completed_step_edges, black)
        edges(self.final_edges, black)
        edges(self.left_edges, blue)
        edges(self.right_edges, red)
        hull(self.left_hull, blue)
        hull(self.right_hull, red)
        hull(self.merged_hull, purple)
        edges(self.hyperplane_edges, green, 3)

        left, right = set(self.left_points), set(self.right_points)
        shown = set(self.step_display_points) if self.step_display_points is not None else set(self.points)
        # All input points remain visible; gray = not currently processed.
        for p in sorted(set(self.points) | shown | left | right):
            color = (QColor(205, 120, 0) if p == self.active_point else
                     blue if p in left else red if p in right else black if p in shown else gray)
            painter.setPen(QPen(color, 1))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(p.x, p.y), 4, 4)

    def clear_all(self):

        self.points = []

        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []
        self.left_edges = []
        self.right_edges = []
        self.clear_overlays()

        self.result_file_mode = False

        self.update()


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

        # 將最終結果與逐步播放狀態分開保存。
        self.step_iterator = None
        self.total_events = 0
        self.event_index = 0
        self.completed_step_diagrams: Dict[frozenset, Diagram] = {}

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

        self.status_label = QLabel(
            "Click canvas to add points."
        )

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
        legend = QLabel("<font color='#285adc'>Blue: left</font> | "
                        "<font color='#dc3232'>Red: right</font> | "
                        "<font color='#009b4b'>Green: HP</font> | "
                        "<font color='#912daa'>Purple dashed: merged hull</font> | "
                        "Dashed blue/red: child hulls | Orange: active base case | Gray: pending")
        legend.setWordWrap(True)
        layout.addWidget(legend)


        container = QWidget()

        container.setLayout(
            layout
        )

        self.setCentralWidget(
            container
        )

    def prepare_algorithm(self):
        points = _sorted_unique(self.canvas.points)
        if not points:
            return False
        self.current_diagram = None
        self.steps = []
        self.step_iterator = _divide_events(points, self.steps)
        self.total_events = 5*len(points)-4
        self.event_index = 0
        self.completed_step_diagrams = {}
        self.canvas.step_display_points = []
        self.canvas.completed_step_edges = []
        self.canvas.final_edges = []
        self.canvas.clear_overlays()
        self.canvas.result_file_mode = False
        return True

    def reset_step_playback(self):
        if self.step_iterator is not None:
            self.step_iterator.close()
        self.step_iterator = None
        self.total_events = 0
        self.event_index = 0
        self.completed_step_diagrams = {}
        self.canvas.step_display_points = None
        self.canvas.completed_step_edges = []
        self.canvas.clear_overlays()

    def refresh_completed_step_edges(
        self,
        excluded_diagrams=None
    ):
        """合併已完成的子圖，避免重複繪製線段。"""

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
        """新增點後，清除所有計算結果與逐步播放狀態。"""

        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            f"Point added. {len(self.canvas.points)} input point(s)."
        )

    def run_algorithm(self):

        if not self.canvas.points:

            QMessageBox.warning(
                self,
                "Warning",
                "No input points."
            )

            return

        self.reset_step_playback()
        self.current_diagram = None
        self.canvas.final_edges = []

        try:
            diagram, steps = compute_voronoi(self.canvas.points)
        except Exception as exc:
            QMessageBox.critical(self, "Algorithm error", str(exc))
            return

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

    def step_algorithm(self):
        if not self.canvas.points:
            QMessageBox.warning(self, "Warning", "No input points.")
            return
        if self.event_index == 0 and self.step_iterator is None:
            if not self.prepare_algorithm():
                return
        if self.event_index >= self.total_events:
            self.status_label.setText("All Step-by-Step events completed. Run for a clean final diagram.")
            return
        try:
            event = next(self.step_iterator)
        except Exception as exc:
            QMessageBox.critical(self, "Algorithm error", str(exc))
            self.reset_step_playback()
            self.canvas.update()
            return
        self.event_index += 1
        c = self.canvas
        c.clear_overlays()
        self.refresh_completed_step_edges()
        if event.kind == "DIVIDE":
            c.left_points = event.left_points
            c.right_points = event.right_points
            if c.left_points[-1].x < c.right_points[0].x:
                c.divide_x = (c.left_points[-1].x + c.right_points[0].x)/2
            message = f"Divide | Left = {len(c.left_points)}, Right = {len(c.right_points)}"
        elif event.kind == "SHOW_POINT":
            if event.point not in c.step_display_points:
                c.step_display_points.append(event.point)
            c.active_point = event.point
            # A one-point base case has no VD edge.
            message = f"Base case | ({clean_output_number(event.point.x)}, {clean_output_number(event.point.y)})"
        elif event.kind in ("BEFORE_MERGE", "SHOW_HP"):
            left, right = event.left, event.right
            self.refresh_completed_step_edges([left, right])
            c.left_points, c.right_points = left.sites, right.sites
            c.left_edges, c.right_edges = diagram_edges(left), diagram_edges(right)
            c.left_hull, c.right_hull = left.hull, right.hull
            if event.kind == "SHOW_HP":
                c.hyperplane_edges = [s for e in event.hyperplane if (s := visible_edge(e)) is not None]
                message = "Hyperplane | Green = actual merge HP; child edges are not trimmed yet"
            else:
                message = f"Before Merge | Left = {len(left.sites)}, Right = {len(right.sites)} | dashed = child hulls"
        elif event.kind == "AFTER_MERGE":
            left, right, merged = event.left, event.right, event.merged
            self.completed_step_diagrams.pop(frozenset(left.sites), None)
            self.completed_step_diagrams.pop(frozenset(right.sites), None)
            self.completed_step_diagrams[frozenset(merged.sites)] = merged
            self.refresh_completed_step_edges()
            c.merged_hull = merged.hull
            message = f"After Merge | {len(merged.sites)} sites | invalid edges removed; purple = merged hull"
        else:
            raise RuntimeError(f"Unknown step: {event.kind}")
        if self.event_index == self.total_events:
            # All visual steps have run; collect the recursive return value.
            self.current_diagram = _finish(self.step_iterator)
            self.step_iterator = None
        self.status_label.setText(f"{self.event_index}/{self.total_events} | {message}")
        c.update()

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
