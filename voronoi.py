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


CANVAS_WIDTH = 600
CANVAS_HEIGHT = 600

EPS = 1e-7

# 遞迴合併時，頂點可能落在畫布外；先保留較大的計算範圍，
# 等到繪圖或輸出時再裁切。
MERGE_EXTENT = 1_000_000_000.0


@dataclass(frozen=True, order=True)
class Point:
    x: float
    y: float


@dataclass
class Segment:
    start: Point
    end: Point


@dataclass
class VoronoiEdge:
    """可繪製的邊，以及產生這條邊的兩個生成點。"""
    start: Point
    end: Point
    site1: Point
    site2: Point


@dataclass
class Diagram:
    """
    cells：
        key   = 生成點
        value = 該點的 Voronoi 區域多邊形

    voronoi_edges：
        由分治合併產生、保留生成點資訊的邊
    """
    sites: List[Point]
    cells: Dict[Point, List[Point]]
    voronoi_edges: Optional[List[VoronoiEdge]] = None


@dataclass
class MergeStep:
    left: Diagram
    right: Diagram
    merged: Diagram


@dataclass
class StepEvent:
    """「逐步執行」按鈕所執行的一個畫面動作。"""
    kind: str
    point: Optional[Point] = None
    diagram: Optional[Diagram] = None
    left: Optional[Diagram] = None
    right: Optional[Diagram] = None
    merged: Optional[Diagram] = None
    hyperplane: Optional[List[VoronoiEdge]] = None


def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def almost_equal(a: float, b: float) -> bool:
    return abs(a - b) < EPS


def same_point(a: Point, b: Point) -> bool:
    return almost_equal(a.x, b.x) and almost_equal(a.y, b.y)


def normalize_point(p: Point) -> Point:
    # 將繪製用的點限制在畫布範圍內。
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


def make_single_site_diagram(site: Point) -> Diagram:
    # 尚未合併時，單一生成點的區域就是整個畫布。
    return Diagram(
        sites=[site],
        cells={
            site: initial_canvas_polygon()
        }
    )


def cross(origin: Point, a: Point, b: Point) -> float:
    """計算向量 OA 與 OB 的二維有向叉積。"""

    return (
        (a.x - origin.x) * (b.y - origin.y)
        - (a.y - origin.y) * (b.x - origin.x)
    )


def convex_hull(points: List[Point]) -> List[Point]:
    """以固定的逆時針順序回傳凸包頂點，並去除重複點。"""

    unique = sorted(
        set(points),
        key=lambda p: (p.x, p.y)
    )

    if len(unique) <= 2:
        return unique

    lower = []

    for point in unique:
        while (
            len(lower) >= 2
            and cross(lower[-2], lower[-1], point) <= EPS
        ):
            lower.pop()

        lower.append(point)

    upper = []

    for point in reversed(unique):
        while (
            len(upper) >= 2
            and cross(upper[-2], upper[-1], point) <= EPS
        ):
            upper.pop()

        upper.append(point)

    # 上、下橋接點會決定合併分界線的起點與終點。
    return lower[:-1] + upper[:-1]


def _find_common_tangent(
    left_hull: List[Point],
    right_hull: List[Point],
    upper: bool
) -> Tuple[Point, Point]:
    """逐一檢查凸包點對，找出支撐橋接線。"""

    if not left_hull or not right_hull:
        raise ValueError("Both hulls need at least one site.")

    all_points = left_hull + right_hull
    candidates = []

    for left_site in left_hull:
        for right_site in right_hull:
            side_values = [
                cross(left_site, right_site, point)
                for point in all_points
            ]

            # 螢幕座標的 y 軸向下，因此上橋下方的點會得到正叉積。
            valid = (
                all(value >= -EPS for value in side_values)
                if upper
                else all(value <= EPS for value in side_values)
            )

            if valid:
                average_y = (left_site.y + right_site.y) / 2.0
                vertical_tie_break = average_y if upper else -average_y

                candidates.append(
                    (
                        distance(left_site, right_site),
                        vertical_tie_break,
                        left_site.x,
                        left_site.y,
                        right_site.x,
                        right_site.y,
                        left_site,
                        right_site,
                    )
                )

    if not candidates:
        raise RuntimeError("Could not find a common hull tangent.")

    # 若所有點共線，以距離決定相鄰點，避免橋接線跨過多個點。
    best = min(candidates)

    return best[-2], best[-1]


def find_upper_tangent(
    left_hull: List[Point],
    right_hull: List[Point]
) -> Tuple[Point, Point]:
    return _find_common_tangent(left_hull, right_hull, True)


def find_lower_tangent(
    left_hull: List[Point],
    right_hull: List[Point]
) -> Tuple[Point, Point]:
    return _find_common_tangent(left_hull, right_hull, False)


def perpendicular_bisector_line(
    p1: Point,
    p2: Point
) -> Tuple[float, float, float]:
    """回傳垂直平分線 ax + by = c 的係數 a、b、c。"""

    if same_point(p1, p2):
        raise ValueError("A bisector needs two different sites.")

    # 展開兩點距離相等的式子，可得此直線形式。
    a = p2.x - p1.x
    b = p2.y - p1.y
    c = (
        p2.x * p2.x
        + p2.y * p2.y
        - p1.x * p1.x
        - p1.y * p1.y
    ) / 2.0

    return a, b, c


def _clip_infinite_line_to_box(
    line: Tuple[float, float, float],
    minimum_x: float,
    maximum_x: float,
    minimum_y: float,
    maximum_y: float
) -> Optional[Segment]:
    """將無限延伸的直線裁切到軸對齊矩形範圍內。"""

    a, b, c = line
    intersections = []

    if abs(b) > EPS:
        for x in (minimum_x, maximum_x):
            y = (c - a * x) / b

            if minimum_y - EPS <= y <= maximum_y + EPS:
                intersections.append(
                    Point(
                        x,
                        max(minimum_y, min(maximum_y, y))
                    )
                )

    if abs(a) > EPS:
        for y in (minimum_y, maximum_y):
            x = (c - b * y) / a

            if minimum_x - EPS <= x <= maximum_x + EPS:
                intersections.append(
                    Point(
                        max(minimum_x, min(maximum_x, x)),
                        y
                    )
                )

    unique = []

    for point in intersections:
        if not any(same_point(point, old) for old in unique):
            unique.append(point)

    if len(unique) < 2:
        return None

    # 直線經過角落時，可能會產生兩個以上的交點候選。
    best_pair = max(
        (
            (first, second)
            for i, first in enumerate(unique)
            for second in unique[i + 1:]
        ),
        key=lambda pair: distance(pair[0], pair[1])
    )

    return Segment(*best_pair)


def clip_infinite_line_to_canvas(
    line: Tuple[float, float, float]
) -> Optional[Segment]:
    """將無限延伸的直線裁切到矩形畫布範圍內。"""

    return _clip_infinite_line_to_box(
        line,
        0.0,
        float(CANVAS_WIDTH),
        0.0,
        float(CANVAS_HEIGHT)
    )


def clip_segment_to_canvas(
    segment: Segment
) -> Optional[Segment]:
    """使用 Liang-Barsky 演算法將線段裁切到畫布範圍內。"""

    x0 = segment.start.x
    y0 = segment.start.y
    dx = segment.end.x - x0
    dy = segment.end.y - y0
    entering = 0.0
    leaving = 1.0

    for boundary_delta, boundary_distance in (
        (-dx, x0),
        (dx, CANVAS_WIDTH - x0),
        (-dy, y0),
        (dy, CANVAS_HEIGHT - y0),
    ):
        if abs(boundary_delta) <= EPS:
            if boundary_distance < -EPS:
                return None

            continue

        ratio = boundary_distance / boundary_delta

        if boundary_delta < 0:
            entering = max(entering, ratio)
        else:
            leaving = min(leaving, ratio)

        if entering > leaving:
            return None

    start = normalize_point(
        Point(
            x0 + entering * dx,
            y0 + entering * dy
        )
    )
    end = normalize_point(
        Point(
            x0 + leaving * dx,
            y0 + leaving * dy
        )
    )

    if distance(start, end) <= EPS:
        return None

    return Segment(start, end)


def _bisector_direction(
    left_site: Point,
    right_site: Point
) -> Tuple[float, float]:
    """調整平分線方向，讓左側生成點維持在線的左側。"""

    a, b, _ = perpendicular_bisector_line(left_site, right_site)
    dx = -b
    dy = a
    midpoint = Point(
        (left_site.x + right_site.x) / 2.0,
        (left_site.y + right_site.y) / 2.0
    )
    side = (
        dx * (left_site.y - midpoint.y)
        - dy * (left_site.x - midpoint.x)
    )

    if side < 0:
        dx = -dx
        dy = -dy

    length = math.hypot(dx, dy)

    return dx / length, dy / length


def _ray_segment_intersection(
    origin: Point,
    direction: Tuple[float, float],
    start: Point,
    end: Point
):
    """射線向前相交時，回傳交點與射線參數。"""

    rx, ry = direction
    sx = end.x - start.x
    sy = end.y - start.y
    denominator = rx * sy - ry * sx

    if abs(denominator) <= EPS:
        return None

    qx = start.x - origin.x
    qy = start.y - origin.y
    ray_parameter = (qx * sy - qy * sx) / denominator
    segment_parameter = (qx * ry - qy * rx) / denominator

    if (
        ray_parameter <= EPS
        or segment_parameter < -EPS
        or segment_parameter > 1.0 + EPS
    ):
        return None

    point = Point(
        origin.x + ray_parameter * rx,
        origin.y + ray_parameter * ry
    )

    return point, ray_parameter


def _other_generator(
    edge: VoronoiEdge,
    active_site: Point
) -> Optional[Point]:
    if same_point(edge.site1, active_site):
        return edge.site2

    if same_point(edge.site2, active_site):
        return edge.site1

    return None


def diagram_voronoi_edges(
    diagram: Diagram
) -> List[VoronoiEdge]:
    """回傳帶有生成點資訊的邊；必要時由區域多邊形推導。"""

    if diagram.voronoi_edges is not None:
        return list(diagram.voronoi_edges)

    records = {}

    for site, polygon in diagram.cells.items():
        for index in range(len(polygon)):
            start = polygon[index]
            end = polygon[(index + 1) % len(polygon)]

            if (
                distance(start, end) < EPS
                or is_canvas_border_segment(start, end)
            ):
                continue

            key = segment_key(start, end)

            if key not in records:
                records[key] = [start, end, []]

            if site not in records[key][2]:
                records[key][2].append(site)

    result = []

    for start, end, owners in records.values():
        if len(owners) >= 2:
            result.append(
                VoronoiEdge(
                    start,
                    end,
                    owners[0],
                    owners[1]
                )
            )

    return result


def _ordered_canvas_endpoints(
    segment: Segment,
    direction: Tuple[float, float]
) -> Tuple[Point, Point]:
    dx, dy = direction
    first_projection = segment.start.x * dx + segment.start.y * dy
    second_projection = segment.end.x * dx + segment.end.y * dy

    if first_projection <= second_projection:
        return segment.start, segment.end

    return segment.end, segment.start


def trace_hyperplane(
    left_diagram: Diagram,
    right_diagram: Diagram,
    upper_tangent: Tuple[Point, Point],
    lower_tangent: Tuple[Point, Point]
) -> List[VoronoiEdge]:
    """從上橋追蹤到下橋，取得由多段線組成的分界線。"""

    left_edges = diagram_voronoi_edges(left_diagram)
    right_edges = diagram_voronoi_edges(right_diagram)
    active_left, active_right = upper_tangent
    lower_left, lower_right = lower_tangent
    current_point = None
    hyperplane = []
    previous_hits = set()
    max_iterations = 10 * (
        len(left_diagram.sites)
        + len(right_diagram.sites)
    )

    for _ in range(max_iterations):
        line = perpendicular_bisector_line(
            active_left,
            active_right
        )
        clipped = _clip_infinite_line_to_box(
            line,
            -MERGE_EXTENT,
            MERGE_EXTENT,
            -MERGE_EXTENT,
            MERGE_EXTENT
        )

        if clipped is None:
            raise RuntimeError("Active bisector does not cross the canvas.")

        direction = _bisector_direction(
            active_left,
            active_right
        )
        line_start, line_end = _ordered_canvas_endpoints(
            clipped,
            direction
        )

        if current_point is None:
            current_point = line_start

        exit_hit = _ray_segment_intersection(
            current_point,
            direction,
            line_start,
            line_end
        )

        if exit_hit is None:
            # 起始位置在邊界上時，前方端點就是 line_end。
            exit_point = line_end
            exit_parameter = distance(current_point, line_end)
        else:
            exit_point, exit_parameter = exit_hit

        if (
            same_point(active_left, lower_left)
            and same_point(active_right, lower_right)
        ):
            if distance(current_point, exit_point) > EPS:
                hyperplane.append(
                    VoronoiEdge(
                        current_point,
                        exit_point,
                        active_left,
                        active_right
                    )
                )

            return hyperplane

        candidates = []

        for side, edges, active_site in (
            ("left", left_edges, active_left),
            ("right", right_edges, active_right),
        ):
            for edge_index, edge in enumerate(edges):
                next_site = _other_generator(edge, active_site)

                if next_site is None:
                    continue

                # 只略過前一個交點用過的邊；追蹤後續路徑時仍可能再次相交。
                if (side, edge_index) in previous_hits:
                    continue

                hit = _ray_segment_intersection(
                    current_point,
                    direction,
                    edge.start,
                    edge.end
                )

                if hit is None:
                    continue

                hit_point, ray_parameter = hit

                if ray_parameter <= exit_parameter + EPS:
                    candidates.append(
                        (
                            ray_parameter,
                            side,
                            edge_index,
                            hit_point,
                            next_site,
                        )
                    )

        if not candidates:
            raise RuntimeError(
                "Hyperplane tracing reached the internal boundary "
                "before the lower tangent pair."
            )

        nearest_parameter = min(item[0] for item in candidates)
        nearest = [
            item
            for item in candidates
            if abs(item[0] - nearest_parameter) <= 1e-5
        ]
        hit_point = nearest[0][3]

        if distance(current_point, hit_point) > EPS:
            hyperplane.append(
                VoronoiEdge(
                    current_point,
                    hit_point,
                    active_left,
                    active_right
                )
            )

        # 分界線是由多段直線組成；遇到子圖的 Voronoi 邊時，
        # 就切換該側目前使用的生成點。
        current_hits = set()

        for side in ("left", "right"):
            side_hits = [item for item in nearest if item[1] == side]

            if not side_hits:
                continue

            target = lower_left if side == "left" else lower_right
            chosen = next(
                (
                    item for item in side_hits
                    if same_point(item[4], target)
                ),
                min(
                    side_hits,
                    key=lambda item: (
                        item[4].x,
                        item[4].y
                    )
                )
            )

            if side == "left":
                active_left = chosen[4]
            else:
                active_right = chosen[4]

            current_hits.add((side, chosen[2]))

        previous_hits = current_hits
        current_point = hit_point

    raise RuntimeError("Hyperplane tracing exceeded its safety limit.")


def _segment_intersection_parameter(
    first_start: Point,
    first_end: Point,
    second_start: Point,
    second_end: Point
):
    """相交時回傳交點在第一條線段上的參數。"""

    rx = first_end.x - first_start.x
    ry = first_end.y - first_start.y
    sx = second_end.x - second_start.x
    sy = second_end.y - second_start.y
    denominator = rx * sy - ry * sx

    if abs(denominator) <= EPS:
        return None

    qx = second_start.x - first_start.x
    qy = second_start.y - first_start.y
    first_parameter = (qx * sy - qy * sx) / denominator
    second_parameter = (qx * ry - qy * rx) / denominator

    if (
        -EPS <= first_parameter <= 1.0 + EPS
        and -EPS <= second_parameter <= 1.0 + EPS
    ):
        return max(0.0, min(1.0, first_parameter))

    return None


def _trim_diagram_edges(
    diagram: Diagram,
    hyperplane: List[VoronoiEdge],
    keep_left_side: bool,
    opposing_sites: Optional[List[Point]] = None
) -> List[VoronoiEdge]:
    """在與分界線的交點切開子圖邊，並保留有效的一側。"""

    if not hyperplane:
        return diagram_voronoi_edges(diagram)

    trimmed = []
    if opposing_sites is None:
        opposing_sites = sorted(
            {
                edge.site2 if keep_left_side else edge.site1
                for edge in hyperplane
            },
            key=lambda site: (site.x, site.y)
        )

    for edge in diagram_voronoi_edges(diagram):
        parameters = [0.0, 1.0]

        for hp_edge in hyperplane:
            parameter = _segment_intersection_parameter(
                edge.start,
                edge.end,
                hp_edge.start,
                hp_edge.end
            )

            if parameter is not None:
                parameters.append(parameter)

        parameters = sorted(set(round(value, 10) for value in parameters))

        for start_parameter, end_parameter in zip(
            parameters,
            parameters[1:]
        ):
            # 在較大的內部範圍中，參數可能非常接近，
            # 但對應到畫布上的線段仍可能很長。
            if end_parameter <= start_parameter:
                continue

            dx = edge.end.x - edge.start.x
            dy = edge.end.y - edge.start.y
            start = Point(
                edge.start.x + start_parameter * dx,
                edge.start.y + start_parameter * dy
            )
            end = Point(
                edge.start.x + end_parameter * dx,
                edge.start.y + end_parameter * dy
            )
            midpoint = Point(
                (start.x + end.x) / 2.0,
                (start.y + end.y) / 2.0
            )
            generator_distance = distance(midpoint, edge.site1)

            # 分界線交點會把原邊切成數段；只保留子圖生成點
            # 不比分界線另一側生成點更遠的部分。
            keep = all(
                generator_distance
                <= distance(midpoint, site) + 1e-5
                for site in opposing_sites
            )

            if keep and distance(start, end) > EPS:
                trimmed.append(
                    VoronoiEdge(
                        start,
                        end,
                        edge.site1,
                        edge.site2
                    )
                )

    return trimmed


def trim_left_diagram(
    diagram: Diagram,
    hyperplane: List[VoronoiEdge],
    opposing_sites: Optional[List[Point]] = None
) -> List[VoronoiEdge]:
    # 移除左側 Voronoi 圖中位於分界線右側的部分。
    return _trim_diagram_edges(
        diagram,
        hyperplane,
        True,
        opposing_sites
    )


def trim_right_diagram(
    diagram: Diagram,
    hyperplane: List[VoronoiEdge],
    opposing_sites: Optional[List[Point]] = None
) -> List[VoronoiEdge]:
    # 移除右側 Voronoi 圖中位於分界線左側的部分。
    return _trim_diagram_edges(
        diagram,
        hyperplane,
        False,
        opposing_sites
    )


def combine_merged_diagram(
    left: Diagram,
    right: Diagram,
    trimmed_left: List[VoronoiEdge],
    hyperplane: List[VoronoiEdge],
    trimmed_right: List[VoronoiEdge]
) -> Diagram:
    """合併裁切後的子圖邊與分界線，並去除重複線段。"""

    combined = {}

    for edge in trimmed_left + trimmed_right + hyperplane:
        start, end = canonical_segment(edge.start, edge.end)
        combined[segment_key(start, end)] = VoronoiEdge(
            start,
            end,
            edge.site1,
            edge.site2
        )

    result_edges = list(combined.values())
    result_edges.sort(
        key=lambda edge: (
            edge.start.x,
            edge.start.y,
            edge.end.x,
            edge.end.y,
        )
    )

    return Diagram(
        sites=sorted(
            set(left.sites + right.sites),
            key=lambda point: (point.x, point.y)
        ),
        # 合併後以保留生成點資訊的邊表示，不重新計算子圖的區域多邊形。
        cells={},
        voronoi_edges=result_edges
    )


def merge_diagrams_with_debug(
    left: Diagram,
    right: Diagram
) -> Tuple[Diagram, List[VoronoiEdge]]:
    # 合併第一步：分別計算左右兩側的凸包。
    left_hull = convex_hull(left.sites)
    right_hull = convex_hull(right.sites)

    # 共切線決定分界線起始與結束時使用的生成點組合。
    upper_tangent = find_upper_tangent(left_hull, right_hull)
    lower_tangent = find_lower_tangent(left_hull, right_hull)

    hyperplane = trace_hyperplane(
        left,
        right,
        upper_tangent,
        lower_tangent
    )

    trimmed_left = trim_left_diagram(
        left,
        hyperplane,
        right.sites
    )
    trimmed_right = trim_right_diagram(
        right,
        hyperplane,
        left.sites
    )

    merged = combine_merged_diagram(
        left,
        right,
        trimmed_left,
        hyperplane,
        trimmed_right
    )

    # 回傳實際用於裁切與合併的分界線，供逐步模式直接顯示，
    # 避免再次追蹤計算。
    return merged, hyperplane


def merge_diagrams(
    left: Diagram,
    right: Diagram
) -> Diagram:
    merged, _ = merge_diagrams_with_debug(left, right)

    return merged


def divide_and_conquer(
    points: List[Point],
    steps: List[MergeStep]
) -> Diagram:

    points = sorted(
        points,
        key=lambda p: (p.x, p.y)
    )

    n = len(points)

    # 遞迴終止條件
    if n == 1:
        return make_single_site_diagram(points[0])

    # 點數為奇數時，多出的點分到左側；例如 3 點會分成 [P1, P2] | [P3]。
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
    """移除重複點後執行分治演算法。"""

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
    """依照演算法的遞迴順序建立逐步播放事件。"""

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
        """依照分治流程遞迴，並記錄每次按鈕操作的事件。"""

        recursive_points = sorted(
            recursive_points,
            key=lambda p: (p.x, p.y)
        )

        if len(recursive_points) == 1:
            point = recursive_points[0]

            # 遞迴到葉節點時，才顯示該生成點。
            events.append(
                StepEvent(
                    kind="SHOW_POINT",
                    point=point
                )
            )

            return make_single_site_diagram(point)

        # 逐步模式必須使用與分治演算法相同的切分規則：多出的點放左側。
        mid = (len(recursive_points) + 1) // 2

        left = solve_recursive(
            recursive_points[:mid]
        )
        right = solve_recursive(
            recursive_points[mid:]
        )

        merged, hyperplane = merge_diagrams_with_debug(
            left,
            right
        )

        if len(recursive_points) == 2:
            # 兩點的基本情況分成三個畫面動作：
            # 顯示 P1、顯示 P2，最後畫出兩點的平分線。
            events.append(
                StepEvent(
                    kind="SOLVE_PAIR",
                    diagram=merged
                )
            )
        else:
            # 每次較高層級的合併前，都先停下來顯示左右子圖。
            events.append(
                StepEvent(
                    kind="BEFORE_MERGE",
                    left=left,
                    right=right,
                    hyperplane=hyperplane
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

    # 分治合併後的圖已儲存裁切過且帶有生成點資訊的邊；
    # 傳給畫面與輸出時仍轉成一般線段。
    if diagram.voronoi_edges is not None:
        for edge in diagram.voronoi_edges:
            clipped = clip_segment_to_canvas(
                Segment(edge.start, edge.end)
            )

            if clipped is None:
                continue

            start, end = canonical_segment(
                clipped.start,
                clipped.end
            )
            edges[segment_key(start, end)] = Segment(start, end)

        result = list(edges.values())
        result.sort(
            key=lambda edge: (
                edge.start.x,
                edge.start.y,
                edge.end.x,
                edge.end.y,
            )
        )

        return result

    for polygon in diagram.cells.values():

        if len(polygon) < 2:
            continue

        for i in range(len(polygon)):

            a = polygon[i]
            b = polygon[(i + 1) % len(polygon)]

            if distance(a, b) < EPS:
                continue

            # 畫布邊界不屬於 Voronoi 邊。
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


def read_test_file(path: str) -> List[List[Point]]:

    tokens = []

    # 先移除註解，再切分測試資料中的欄位。
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            # 移除註解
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

        self.result_file_mode = False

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
        self.hyperplane_edges = []

        self.points_changed.emit()

        self.update()

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.fillRect(
            self.rect(),
            QColor(255, 255, 255)
        )

        painter.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )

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

        # 先畫已完成的邊，讓目前正在合併的部分更清楚。
        painter.setPen(
            QPen(
                QColor(20, 20, 20),
                2
            )
        )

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

        painter.setPen(
            QPen(
                QColor(0, 180, 80),
                3
            )
        )

        for edge in self.hyperplane_edges:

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
        self.hyperplane_edges = []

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
        self.step_events: List[StepEvent] = []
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

        container = QWidget()

        container.setLayout(
            layout
        )

        self.setCentralWidget(
            container
        )

    def prepare_algorithm(self):

        if not self.canvas.points:
            return False

        # 同時準備最終圖形與逐步播放事件。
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
        self.canvas.hyperplane_edges = []

        return True

    def reset_step_playback(self):
        """將畫布恢復為一般點位顯示，並清除播放狀態。"""

        self.step_events = []
        self.event_index = 0
        self.completed_step_diagrams = {}

        self.canvas.step_display_points = None
        self.canvas.completed_step_edges = []
        self.canvas.left_edges = []
        self.canvas.right_edges = []
        self.canvas.hyperplane_edges = []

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

    def step_algorithm(self):

        if not self.canvas.points:

            QMessageBox.warning(
                self,
                "Warning",
                "No input points."
            )

            return

        # 逐步播放順序與分治演算法的遞迴順序一致。
        if not self.step_events and self.event_index == 0:

            if not self.prepare_algorithm():
                return

        if self.event_index >= len(self.step_events):

            self.canvas.left_edges = []
            self.canvas.right_edges = []
            self.canvas.hyperplane_edges = []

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
            self.canvas.hyperplane_edges = []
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
            self.canvas.hyperplane_edges = []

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
            # 子圖會暫時以不同顏色顯示，不再重複畫成黑色。
            self.refresh_completed_step_edges(
                [event.left, event.right]
            )
            self.canvas.left_edges = diagram_edges(event.left)
            self.canvas.right_edges = diagram_edges(event.right)
            self.canvas.hyperplane_edges = []

            # 這些線段是已用來建立 event.merged 的分界線裁切結果。
            for edge in event.hyperplane or []:
                visible = clip_segment_to_canvas(
                    Segment(edge.start, edge.end)
                )

                if visible is not None:
                    self.canvas.hyperplane_edges.append(visible)

            self.status_label.setText(
                f"Before Merge | Left = {len(event.left.sites)} sites, "
                f"Right = {len(event.right.sites)} sites | "
                "Blue = Left VD, Red = Right VD, Green = HP"
            )

        elif (
            event.kind == "AFTER_MERGE"
            and event.merged is not None
            and event.left is not None
            and event.right is not None
        ):
            self.canvas.left_edges = []
            self.canvas.right_edges = []
            self.canvas.hyperplane_edges = []

            # 以合併後的子圖取代左右兩個已完成的子圖。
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
