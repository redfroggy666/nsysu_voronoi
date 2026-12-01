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

# 只用於滑鼠點重複判斷；幾何拓樸改用 Fraction 精確比較。
EPS = 1e-7


@dataclass(frozen=True, order=True)
class Point:
    """輸入的 generator（站點）。x、y 是畫布座標；排序依 x、再依 y。"""
    x: float
    y: float


@dataclass
class Segment:
    """畫布內可繪製的線段；start、end 是裁切後的兩端點。"""
    start: Point
    end: Point


@dataclass(frozen=True)
class VoronoiEdge:
    """精確的 Voronoi 邊：site1、site2 是兩側等距的 generator。

    邊位於 q(t)=兩站點中點+t*(ay-by, bx-ax)；lo、hi 是 t 的界限，
    None 表示向該方向無限延伸。合併時保留此表示，最後才裁到畫布。
    """
    site1: Point
    site2: Point
    lo: Optional[Fraction]
    hi: Optional[Fraction]


@dataclass
class Diagram:
    """一個遞迴子問題的結果：sites 為已依 (x,y) 排序的點，
    voronoi_edges 為精確邊，hull 為該子圖的凸包頂點。
    """
    sites: List[Point]  # 輸入只排序一次；遞迴切片維持相同順序。
    voronoi_edges: List[VoronoiEdge]
    hull: List[Point]


@dataclass
class MergeStep:
    """一次合併的記錄：左右子圖、合併結果及實際使用的分界 hyperplane。"""
    left: Diagram
    right: Diagram
    merged: Diagram
    hyperplane: List[VoronoiEdge]


@dataclass
class StepEvent:
    """逐步播放的單一畫面指令；非該事件需要的欄位維持 None。

    kind 有 DIVIDE（顯示左右點集）、SHOW_POINT（單點 base case）、
    BEFORE_MERGE（顯示未修剪子圖）、SHOW_HP（加上綠色分界線）、
    AFTER_MERGE（顯示完成的子圖）。point 為目前單點；left/right/merged
    為相關子圖；hyperplane 是合併時計算的邊；left_points/right_points
    是分割畫面使用的左右點集。
    """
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
    # 由輸入／滑鼠的十進位文字轉 Fraction，拓樸判斷不受後續浮點誤差影響。
    return Fraction(str(p.x)), Fraction(str(p.y))


def cross(o, a, b):
    """求向量 OA、OB 的叉積；正值左轉、負值右轉、零值共線。O(1)。"""
    ox, oy = _xy(o)
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return (ax-ox)*(by-oy) - (ay-oy)*(bx-ox)


def _chain(sorted_points, keep_collinear=False):
    """輸入已排序的點；以堆疊建立一側凸包鏈，回傳鏈上點。O(k)。

    新點造成非左轉時彈出中間點，因它不可能是這一側的外凸頂點；
    keep_collinear=True 時保留共線點，供切線橋選擇相鄰站點。
    """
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
    """求子圖凸包，供合併與 GUI 顯示；輸入須已按 (x,y) 排序且不重複。

    回傳沿凸包繞行的點。正向掃描建立畫面上側鏈，反向掃描建立下側鏈；
    去掉兩端重複點後接合。每點最多入鏈一次、出鏈一次，所以掃描 O(n)；
    若輸入未排序，所需排序成本 O(n log n) 不包含在此函式內。
    """
    if len(sorted_points) <= 2:
        return list(sorted_points)
    upper = _chain(sorted_points)
    lower = _chain(reversed(sorted_points))
    return upper[:-1] + lower[:-1]


def _common_tangents(left_sites, right_sites):
    """由左右已排序點集找兩條共同支撐橋，回傳 (upper, lower) 站點對。

    左集位於右集的排序前段。兩次 monotone-chain 掃描在聯集凸包上
    找到從左集跨到右集的相鄰點；共線點須保留，避免跳過中間站點。
    畫布 y 向下增加，所以正向鏈對應畫面上方。已排序前提下 O(n)。
    """
    sites = left_sites + right_sites
    left_set = set(left_sites)
    upper = _chain(sites, keep_collinear=True)
    lower = _chain(reversed(sites), keep_collinear=True)
    def bridge(chain):
        # 凸包鏈由左側走到右側時，跨集合的相鄰邊就是該側切線橋。
        for a, b in zip(chain, chain[1:]):
            if (a in left_set) != (b in left_set):
                return (a, b) if a in left_set else (b, a)
        raise RuntimeError('No common tangent found')
    return bridge(upper), bridge(lower)


def make_single_site_diagram(site):
    return Diagram([site], [], [site])


def _bisector(a, b):
    """輸入兩站點，回傳中點 (mx,my) 與垂直方向 (dx,dy)；O(1)。"""
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return (ax+bx)/2, (ay+by)/2, ay-by, bx-ax


def perpendicular_bisector_line(a, b):
    """回傳兩站點垂直平分線的係數 A、B、C，使 Ax+By=C；O(1)。"""
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return bx-ax, by-ay, (bx*bx+by*by-ax*ax-ay*ay)/2


def _point_at(a, b, t):
    mx, my, dx, dy = _bisector(a, b)
    return mx+t*dx, my+t*dy


def _restrict_interval(a, b, lo, hi, competitors):
    """輸入既有邊的站點與 t 區間，對每個對側站點限制可保留區間。

    回傳修剪後 (lo,hi)，完全無效則回傳 None。把「到 a 的距離不大於
    到 s」代入 q(t) 後得到 t 的一次不等式；依 slope 正負縮緊上／下界，
    空區間立即刪除。只修剪既有邊，不枚舉所有站點對；O(k) 次有理數運算，
    k 為 competitors 數量。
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
    """子圖邊在旋轉掃描座標的紀錄：edge 是原邊，lo/hi 是 v 範圍，
    slope/intercept 定義 u=slope*v+intercept，供目前區間求交。
    """
    edge: VoronoiEdge
    lo: Optional[Fraction]
    hi: Optional[Fraction]
    slope: Fraction
    intercept: Fraction

    def u_at(self, v):
        return self.slope*v+self.intercept


def _sweep_delta(sites):
    """為已排序站點選正有理數 delta；回傳掃描座標的傾斜量。O(n)。

    令 u=x+delta*y、v=y-delta*x；縮小 delta 可使相鄰不同點的 u
    依排序嚴格增加，包含 x 相同的情形。這只是座標變換，不改變圖形。
    """
    delta = Fraction(1)
    for a, b in zip(sites, sites[1:]):
        ax, ay = _xy(a); bx, by = _xy(b)
        if bx > ax and by < ay:
            delta = min(delta, (bx-ax)/(2*(ay-by)))
    return delta


def _sweep_line(a, b, delta):
    """將站點對的平分線改寫為 u=slope*v+intercept。

    回傳原點 v0、參數 t 對 v 的增量 dv、斜率及截距；dv 必須為正，
    因而沿平分線向下追蹤時 v 單調增加。O(1) 有理數運算。
    """
    mx, my, dx, dy = _bisector(a, b)
    u0, v0 = mx+delta*my, my-delta*mx
    du, dv = dx+delta*dy, dy-delta*dx
    if dv <= 0:
        raise RuntimeError('Non-monotone bisector')
    slope = du/dv
    return v0, dv, slope, u0-slope*v0


class _CellChains:
    """每個子圖 cell 的左右兩條 v 單調邊界鏈，供 HP 查找下一交點。

    chains[(site,side)] 存排序後的 _SweepEdge；cursor 記錄已走到哪條邊，
    在整次 trace 中只前進不回退。初始化依邊的 v 起訖點串鏈。
    """
    def __init__(self, diagram, delta):
        """輸入子圖及旋轉量，建立各 cell 邊界鏈；邊數為 m 時預期 O(m)。"""
        raw = {p: [[], []] for p in diagram.sites}
        for edge in diagram.voronoi_edges:
            v0, dv, slope, intercept = _sweep_line(edge.site1, edge.site2, delta)
            rec = _SweepEdge(edge, None if edge.lo is None else v0+dv*edge.lo,
                            None if edge.hi is None else v0+dv*edge.hi,
                            slope, intercept)
            # 站點已排序：site1 位於較小 u 側；同一條邊分別是兩個 cell 的邊界。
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
        """將指定鏈的 cursor 推到 v 所在位置，回傳 (chain,index)。

        單次成本與跨過的邊數成正比；同一 cursor 在整次追蹤中最多跨過鏈長。
        """
        chain = self.chains[key]
        i = self.cursor[key]
        if v is not None:
            while i < len(chain) and chain[i].hi is not None and chain[i].hi <= v:
                i += 1
        self.cursor[key] = i
        return chain, i

    def active_edges(self, site, v):
        """輸入目前 generator 與高度，產生其左右鏈當前的最多兩條邊。"""
        for side in (0, 1):
            chain, i = self.advance((site, side), v)
            if i < len(chain):
                rec = chain[i]
                if rec.lo is not None and (v is None or rec.lo > v):
                    raise RuntimeError('Active generator is outside its cell')
                yield rec

    def tied_sites(self, site, u, v):
        """從交點沿相接子圖邊走訪，回傳在 (u,v) 同距的全部站點。

        每次只檢查各站點 cursor 附近的邊；退化共圓點可能使單次走訪很多
        站點。cursor 的前進可攤銷，但此處的圖走訪未另存跨事件的已訪狀態。
        """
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
    """交點處選下一組跨左右子圖的 active generator，回傳 (left,right)。

    同距站點在同一圓上；用向量角度極值選圓下側的相鄰跨集合站點，
    不需排序。成本 O(|tied_left|+|tied_right|) 次精確比較。
    """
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
    """從上切線沿左右子圖的分界 HP 走到下切線，回傳精確邊列表。

    輸入為兩個已合併完成的子圖及其上下共同切線站點對。先把子圖邊界
    建成 v 單調鏈，再從 upper_tangent 的平分線開始，逐段尋找與目前
    左／右 cell 邊界的最早交點；交點處更新 active generator pair。
    到 lower_tangent 且下方沒有下一個邊界端點時，補上最後的無界射線。

    設 m 為兩子圖邊數、h 為輸出 HP 段數、T 為各交點同距站點走訪總量。
    建鏈及 cursor 推進合計 O(m)；每個掃描區間只查最多四條 active 邊，
    每段與每次交點更新另花 O(1)，因此算術操作數為 O(m+h+T)。
    若有效平面 VD 的 HP 段數與同距走訪總量均為 O(n)，且 m=O(n)，
    才得到 O(n)。程式本身未用跨交點的 visited 限制 T；visited 只避免
    重複站點對，因此不能單憑 cursor 宣稱所有退化輸入皆 O(n)。
    Fraction 位元運算成本也不包含在上述算術操作數中。
    """
    delta = _sweep_delta(left.sites+right.sites)
    lc, rc = _CellChains(left, delta), _CellChains(right, delta)
    pair = upper_tangent
    hp = []
    visited = set()
    sweep = None
    start = None
    while True:
        # 每個站點對至多追蹤一次；重複代表路徑未向下正常前進。
        if pair in visited:
            raise RuntimeError('Hyperplane trace repeated a pair')
        visited.add(pair)
        a, b = pair
        v0, dv, slope, intercept = _sweep_line(a, b, delta)
        # start 是上一交點的 v；轉回此站點對的 t，讓相鄰 HP 段端點接合。
        lo = None if start is None else (start-v0)/dv
        while True:
            # 僅查目前左右 cell 各兩側邊界，避免每一步掃描整張子圖。
            active = list(lc.active_edges(a, sweep)) + list(rc.active_edges(b, sweep))
            ends = [r.hi for r in active if r.hi is not None]
            slab_end = min(ends) if ends else None
            hits = []
            for rec in active:
                # 平行線沒有唯一交點；其餘交點必須在目前掃描區間內且向下。
                if slope == rec.slope:
                    continue
                v = (rec.intercept-intercept)/(slope-rec.slope)
                if (sweep is None or v > sweep) and (slab_end is None or v <= slab_end):
                    hits.append(v)
            if hits:
                # 最早交點就是下一次從左 VD 或右 VD 切換 cell 的位置；
                # active 包含兩側，故同一比較同時涵蓋兩種相交來源。
                hit = min(hits)
                hi = (hit-v0)/dv
                hp.append(VoronoiEdge(a, b, lo, hi))
                u = slope*hit+intercept
                # 頂點可能同時碰到多條子圖邊；先收集同距站點再選下一對。
                pair = _outgoing_pair(lc.tied_sites(a,u,hit), rc.tied_sites(b,u,hit),u,hit,delta)
                start = sweep = hit
                break
            if slab_end is None:
                # 已無下一個有限邊界；只有當前 pair 是下切線才算走完。
                if pair != lower_tangent:
                    raise RuntimeError('Hyperplane did not reach lower tangent')
                hp.append(VoronoiEdge(a,b,lo,None))
                return hp
            sweep = slab_end
            # 尚未碰到 HP 交點，越過 cell 邊界端點並推進相應 cursor。


def _trim_diagram_edges(diagram, opposing_sites):
    """輸入子圖與 HP 上出現的對側站點，回傳仍最近的既有子圖邊。

    原左右 VD 的邊只保證在各自點集內有效；直接聯集可能把對側點更近的
    線段留下。逐邊與對側站點的最近點半平面相交，空區間刪除，
    非空區間保留其截短部分。成本 O(m*k) 次有理數運算，
    m 為此子圖邊數、k 為對側 HP generator 數；最壞可為 O(n²)。
    """
    trimmed = []
    for e in diagram.voronoi_edges:
        interval = _restrict_interval(e.site1, e.site2, e.lo, e.hi, opposing_sites)
        if interval is not None:
            trimmed.append(VoronoiEdge(e.site1, e.site2, *interval))
    return trimmed


def trim_left_diagram(diagram, hyperplane):
    """以 HP 的右側 generator 修剪左子圖，回傳左側可保留邊。

    子 cell 為凸集合；若左邊某點已被右側站點搶走，從其左 generator
    走到該點會穿過 HP，穿越處的右側 generator 已足以排除無效部分。
    dict.fromkeys 去重且保留出現順序。成本見 _trim_diagram_edges。
    """
    opposing = list(dict.fromkeys(e.site2 for e in hyperplane))
    return _trim_diagram_edges(diagram, opposing)


def trim_right_diagram(diagram, hyperplane):
    """對稱地以 HP 的左側 generator 修剪右子圖，回傳保留邊。"""
    opposing = list(dict.fromkeys(e.site1 for e in hyperplane))
    return _trim_diagram_edges(diagram, opposing)


def combine_merged_diagram(left, right, trimmed_left, hyperplane, trimmed_right):
    """將已修剪的左右邊與分界 HP 接合，回傳完整 Diagram。

    sites 仍按 (x,y) 排序，並為下一層遞迴重建凸包；凸包掃描 O(n)，
    邊列表接合成本與輸出邊數成正比。
    """
    sites = left.sites + right.sites
    return Diagram(sites, trimmed_left + hyperplane + trimmed_right, convex_hull(sites))


def _merge_stages(left, right):
    """逐步合併兩子圖；每次 yield 回傳 StepEvent 並暫停生成器。

    依序是未修剪的 BEFORE_MERGE、已求 HP 但尚未修剪的 SHOW_HP，
    以及修剪完成的 AFTER_MERGE；生成器最後 return (merged,hp)。
    此順序讓 GUI 能停在助教要看的每個中間狀態。
    """
    # 第一個 yield 發生在切線／HP 計算之前；第二個在修剪之前。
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
    """持續執行事件生成器至結束，回傳其 return 值；可選擇收集所有事件。"""
    while True:
        try:
            event = next(iterator)
        except StopIteration as stop:
            return stop.value
        if events is not None:
            events.append(event)


def merge_diagrams_with_debug(left, right):
    """完整合併兩個 Diagram，回傳 (合併圖, 實際使用的 HP)。"""
    return _finish(_merge_stages(left, right))


def merge_diagrams(left, right):
    """完整合併兩子圖並只回傳 Diagram，供不需 HP 的呼叫者使用。"""
    return merge_diagrams_with_debug(left, right)[0]


def _sorted_unique(points):
    """去除重複輸入點並依 x、再依 y 排序；回傳新列表，O(n log n)。

    左右分割需要這個次序：左 subset 的點在掃描座標中位於右 subset
    之前，才能以共同切線開始、按固定方向追蹤分界。
    """
    return sorted(set(points))


def _divide_events(points, steps):
    """輸入已排序且相異的點與合併紀錄，逐步產生分治事件並回傳 Diagram。

    一點時直接建沒有邊的子圖，是唯一明寫的 base case。其餘點以
    (n+1)//2 切成左側較多一點或等量的兩個連續 subset，先遞迴左側，
    再遞迴右側，最後合併。兩點會有兩個單點與一次 merge；三點先合併
    左側兩點，再與右側單點 merge。yield 與 yield from 都把目前執行
    狀態留在生成器中，直到下一次 next 才繼續，形成 Step-by-Step 暫停。
    單層成本由 merge 決定；若每層合併皆 O(k)，總計 O(n log n)，
    但本實作修剪最壞 O(k²)，不可無條件宣稱整體 O(n log n)。
    """
    if len(points) == 1:
        diagram = make_single_site_diagram(points[0])
        yield StepEvent('SHOW_POINT', point=points[0], merged=diagram)
        return diagram
    mid = (len(points)+1)//2
    # 排序後切連續區段，可維持左右各自的排序，不必在每層重排。
    left_points, right_points = points[:mid], points[mid:]
    yield StepEvent('DIVIDE', left_points=left_points, right_points=right_points)
    left = yield from _divide_events(left_points, steps)
    right = yield from _divide_events(right_points, steps)
    merged, hp = yield from _merge_stages(left, right)
    steps.append(MergeStep(left, right, merged, hp))
    return merged


def divide_and_conquer(points, steps, events=None):
    """輸入已排序相異點及步驟列表，執行同一套分治生成器。

    回傳最終 Diagram；空輸入回傳 None。events 不為 None 時收集事件，
    否則只跑到結束。Run 與逐步模式共用 _divide_events 的計算順序。
    """
    return _finish(_divide_events(points, steps), events) if points else None


def compute_voronoi(points):
    """輸入原始點，去重排序後執行分治；回傳 (Diagram 或 None, merge 步驟)。"""
    points = _sorted_unique(points)
    steps = []
    return divide_and_conquer(points, steps), steps


def build_step_events(points):
    """輸入原始點，回傳 (最終圖, 完整事件列表) 供檢查；GUI 逐次取事件。"""
    points = _sorted_unique(points)
    events = []
    return divide_and_conquer(points, [], events), events


def canonical_segment(a, b):
    return (a, b) if a <= b else (b, a)


def segment_key(a, b):
    a, b = canonical_segment(a, b)
    return round(a.x, 8), round(a.y, 8), round(b.x, 8), round(b.y, 8)


def visible_edge(edge):
    """輸入精確無界邊，回傳裁進 600×600 畫布的 Segment 或 None。

    分別與 x、y 畫布範圍限制 t；空區間不顯示。只供繪圖與輸出，
    合併幾何仍使用未裁切的 VoronoiEdge。O(1)。
    """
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
    """將 Diagram 邊裁到畫布並排序，回傳可顯示線段；e 條邊為 O(e log e)。"""
    if diagram is None:
        return []
    edges = [visible_edge(e) for e in diagram.voronoi_edges]
    return sorted((e for e in edges if e is not None), key=lambda e: (e.start, e.end))


def read_test_file(path):
    """逐行讀入測資檔，回傳多組點列表。

    移除 # 之後的註解後依 token 讀取：先讀點數 n，再讀 n 組 x、y；
    重複直到檔尾或終止用的 0。缺少座標或無效數值會報錯。O(檔案長度)。
    """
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
    """輸入浮點座標，近整數時回傳 int，否則回傳三位小數。"""
    # 避免數值誤差把應為整數的邊界座標寫成近似小數。
    rounded = round(value)

    if abs(value - rounded) < 1e-5:
        return int(rounded)

    return round(value, 3)


def save_result_file(
    path: str,
    points: List[Point],
    diagram: Diagram
):
    """將點與 Diagram 寫為 P/E 文字紀錄；先去重排序點，再裁切並排序邊。"""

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
    """讀取 P/E 結果檔，回傳 (點列表, 可繪製線段列表)；不重新計算 VD。"""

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
    """600×600 的輸入／繪圖畫布。

    points 是原始點，final_edges 是 Run 或讀入結果；step_display_points
    與 completed_step_edges 記錄逐步模式已出現的點、完成的子圖。
    left/right_edges、hyperplane_edges 與 hull 是目前事件的暫時圖層；
    active_point、divide_x 是單點／分割提示；result_file_mode 禁止
    在載入輸出結果後以滑鼠加點。points_changed 通知主視窗清除舊計算。
    """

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
        """清除目前事件的暫時圖層；保留原始點與已完成子圖。"""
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
        """滑鼠左鍵加入相距至少 2 像素的新點，並通知主視窗重設計算。"""

        if self.result_file_mode:
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        position = event.position()

        point = Point(
            position.x(),
            position.y()
        )

        # 距離過近視為同一個滑鼠輸入點，避免生成幾乎重合的站點。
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
        """依固定圖層順序繪製：分割線、已完成／最終邊、左右子圖、
        左右／合併凸包、HP，最後繪製站點；後畫的圖層顯示在上方。

        黑線表示已完成或最終 VD；藍／紅表示待合併的左／右 VD；
        綠線是實際合併的 HP；藍／紅虛線是子凸包，紫虛線是合併凸包。
        橘點為目前單點 base case，灰點尚未處理，黑點已顯示。
        """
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
        # 所有輸入點都可見；未進入目前遞迴／已顯示集合的點用灰色。
        for p in sorted(set(self.points) | shown | left | right):
            color = (QColor(205, 120, 0) if p == self.active_point else
                     blue if p in left else red if p in right else black if p in shown else gray)
            painter.setPen(QPen(color, 1))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(p.x, p.y), 4, 4)

    def clear_all(self):
        """清空輸入點、結果與所有逐步圖層，恢復可滑鼠輸入狀態。"""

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
    """統籌按鈕、測資、演算法與逐步播放的主視窗。

    datasets/dataset_index 記住目前檔案與組別；current_diagram/steps
    保存完成的結果；step_iterator/event_index/total_events 管理逐次 next；
    completed_step_diagrams 以點集合為鍵保存已完成且尚未被上層合併的子圖。
    各按鈕連到同名 handler：Load Input 讀測資、Next Dataset 換下一組、
    Load Output 顯示既有結果、Save Output 寫檔、Run 一次算完、
    Step by Step 每次前進一事件、Clear 重設全部。
    """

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
        """為逐步播放去重排序點並建立惰性生成器；成功回傳 True。

        n 個點的遞迴有 n 個 SHOW_POINT、n-1 個 DIVIDE，以及每次
        merge 的三個畫面事件，故 total_events=5n-4。
        """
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
        """關閉逐步生成器並清空事件／已完成子圖狀態。"""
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
        """從完成的子圖重建黑色邊，依裁切後端點去除重複線段。

        BEFORE_MERGE/SHOW_HP 可排除目前左右子圖，改用藍、紅色顯示；
        其他分支的完成子圖仍保留在背景，不會因暫時圖層清除而消失。
        """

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
        """畫布新增點後，清除舊計算與逐步播放，並更新狀態文字。"""

        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            f"Point added. {len(self.canvas.points)} input point(s)."
        )

    def run_algorithm(self):
        """Run 按鈕：重設逐步播放，從目前全部輸入點計算並畫最終 VD。

        即使先前按過 Step by Step，此 handler 仍重新呼叫 compute_voronoi；
        結果及合併紀錄存入 current_diagram/steps，錯誤顯示對話框。
        """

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
        """Step by Step 按鈕：每次 next 恰好消耗一個 StepEvent。

        DIVIDE 顯示左右 subset；SHOW_POINT 標出單點；BEFORE_MERGE
        顯示藍紅未修剪子圖；SHOW_HP 加上綠色實際分界但仍保留原邊；
        AFTER_MERGE 移除已被合併的子圖記錄，存入新圖並顯示紫色凸包。
        每次先清暫時圖層，再重建其他已完成子圖的黑邊；最末事件後
        收集生成器 return 值作為可儲存的最終 Diagram。
        """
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
            # 單點 base case 只有 cell，沒有可繪製的 Voronoi 邊。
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
            # 所有畫面事件已結束；取出生成器遞迴 return 的最終結果。
            self.current_diagram = _finish(self.step_iterator)
            self.step_iterator = None
        self.status_label.setText(f"{self.event_index}/{self.total_events} | {message}")
        c.update()

    def load_input(self):
        """Load Input 按鈕：讀入測資檔的全部組別，先顯示第一組。"""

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
        """顯示指定組測資並重設上一組的計算與逐步狀態。"""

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
        """Next Dataset 按鈕：依檔案讀取順序前進一組，末組後提示完成。"""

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
        """Save Output 按鈕：將目前已完成的 Diagram 寫成 P/E 文字檔。"""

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
        """Load Output 按鈕：讀入 P/E 檔後直接顯示線段，不重新求解。"""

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
        """Clear 按鈕：清空畫布、測資與演算法播放狀態。"""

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
    """建立 Qt 應用與主視窗，進入 GUI 事件迴圈。"""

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
