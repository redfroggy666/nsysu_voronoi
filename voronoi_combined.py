# $LAN=PYTHON$
# 版權宣告：學號【待填】；中文姓名【待填】；英文姓名【待填】。
# 程式語言：Python 3；本機測試環境：Python 3.14.7、PyQt6 6.12.1。
# ===== BEGIN voronoi_fixed.py =====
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

# 畫布尺寸，也是顯示與輸出線段的裁切範圍。
CANVAS_WIDTH = 600
CANVAS_HEIGHT = 600

# 只用於滑鼠點重複判斷；幾何拓樸改用 Fraction 精確比較。
EPS = 1e-7


@dataclass(frozen=True, order=True)
class Point:
    """輸入的 generator。x、y 是畫布座標；排序依 x、再依 y。"""
    x: float
    y: float


@dataclass
class Segment:
    """畫布內可繪製的線段；start、end 是裁切後的兩端點。"""
    start: Point
    end: Point


@dataclass(frozen=True)
class VoronoiEdge:
    """保存由 site1、site2 產生的 Voronoi 邊，不先裁到畫布。

    邊在兩點的垂直平分線 q(t) 上；lo、hi 限制參數 t 的範圍。
    兩端都是 None 表示整條直線，只有一端是 None 表示射線，
    兩端都是數值表示線段。None 代表該方向無限延伸。
    精確邊留到合併結束，顯示或輸出時才裁切。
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
    """
    保存一次 Step-by-Step 所需的顯示資料。

    根據 kind 決定目前要顯示什麼內容，
    該事件不需要使用的欄位維持 None。
    """

    # 目前的事件種類
    kind: str
    """
    DIVIDE：顯示分割後的左右點集。
    SHOW_POINT：顯示目前處理的單點。
    BEFORE_MERGE：顯示合併前的左右子圖。
    SHOW_HP：顯示計算完成的 Hyperplane。
    AFTER_MERGE：顯示修剪及合併後的子圖。
    """

    # 單點 Base Case 使用
    point: Optional[Point] = None

    # 合併前的左右子圖
    left: Optional[Diagram] = None
    right: Optional[Diagram] = None

    # 合併完成的新子圖
    merged: Optional[Diagram] = None

    # 本次合併所產生的分界線
    hyperplane: Optional[List[VoronoiEdge]] = None

    # Divide 後的左右點集，用於顏色區分
    left_points: Optional[List[Point]] = None
    right_points: Optional[List[Point]] = None


def distance(a, b):
    """計算兩個點之間的歐氏距離。"""

    # sqrt((ax-bx)^2 + (ay-by)^2)
    return math.hypot(a.x - b.x, a.y - b.y)


def almost_equal(a, b):
    """判斷兩個數值是否近似相等。"""

    # 差距小於容許誤差 EPS，就視為相等
    return abs(a - b) < EPS


def same_point(a, b):
    """判斷兩個點的座標是否近似相等。"""

    # x 和 y 座標都必須在容許誤差範圍內
    return almost_equal(a.x, b.x) and almost_equal(a.y, b.y)


# 快取最多 8192 筆座標轉換結果，避免同一個點重複轉換
@lru_cache(maxsize=8192)
def _xy(p):
    """
    將浮點數座標轉換為 Fraction（有理數），
    避免後續幾何計算累積浮點數誤差。
    """

    # 先轉成十進位字串，再轉成精確的分數
    return Fraction(str(p.x)), Fraction(str(p.y))


def cross(o, a, b):
    """
    計算向量 OA 與 OB 的外積，用來判斷三點的轉向。

    畫布座標（y 軸向下）：
        正值：右轉
        負值：左轉
        零值：三點共線

    Time Complexity：O(1)。
    """

    # 取得三個點的精確座標
    ox, oy = _xy(o)
    ax, ay = _xy(a)
    bx, by = _xy(b)

    # OA = (ax-ox, ay-oy)
    # OB = (bx-ox, by-oy)
    # 計算兩個向量的外積
    return (ax-ox)*(by-oy) - (ay-oy)*(bx-ox)


def _chain(sorted_points, keep_collinear=False):
    """
    使用 Stack 建立單側凸包鏈。

    sorted_points：已排序的點。
    keep_collinear：是否保留共線點。

    每個點最多進入與離開 Stack 一次，
    Time Complexity：O(k)，k 為輸入點數。
    """

    # 使用 List 作為 Stack，保存目前的凸包頂點
    chain = []

    for p in sorted_points:

        # 至少需要兩個舊點與一個新點，才能判斷轉向
        while len(chain) >= 2:

            # 使用外積判斷最後兩個點與新點的轉向
            turn = cross(chain[-2], chain[-1], p)

            # 符合凸包所需的轉向，保留原本的點
            # 若允許共線，也保留外積等於 0 的情況
            if turn > 0 or (keep_collinear and turn == 0):
                break

            # 不符合凸包所需的轉向，移除中間點
            chain.pop()

        # 將新點加入凸包鏈
        chain.append(p)

    return chain


def convex_hull(sorted_points):
    """
    使用 Monotone Chain Algorithm 建立凸包。

    輸入：已按照 (x, y) 排序的生成點。
    回傳：依照凸包邊界順序排列的頂點。

    已排序時，Time Complexity：O(n)。
    """

    # 只有一個或兩個點時，所有點都屬於凸包
    if len(sorted_points) <= 2:
        return list(sorted_points)

    # 從左往右建立上凸包鏈
    upper = _chain(sorted_points)

    # 從右往左建立下凸包鏈
    lower = _chain(reversed(sorted_points))

    # 移除兩條凸包鏈接合處的重複端點，再合併成完整凸包
    return upper[:-1] + lower[:-1]


def _common_tangents(left_sites, right_sites):
    """
    找出左右兩組點集的上公切線與下公切線。

    上公切線：Hyperplane 的起始站點對。
    下公切線：Hyperplane 的結束站點對。

    回傳：(上切線站點對, 下切線站點對)。

    已排序的情況下，Time Complexity：O(n)。
    """

    # 合併已排序的左右點集，不需要重新排序
    sites = left_sites + right_sites

    # 使用 set 快速判斷某個點是否屬於左側集合
    left_set = set(left_sites)

    # 建立聯集的上、下凸包鏈
    # 保留共線點，避免跳過中間的生成點
    upper = _chain(sites, keep_collinear=True)
    lower = _chain(reversed(sites), keep_collinear=True)

    def bridge(chain):
        """找出凸包鏈上連接左右集合的相鄰點對。"""

        # 依序取出凸包鏈上的相鄰點
        for a, b in zip(chain, chain[1:]):

            # 若只有其中一個點屬於左集合，
            # 代表這條邊連接了左右兩側
            if (a in left_set) != (b in left_set):

                # 統一回傳順序為 (左側點, 右側點)
                return (a, b) if a in left_set else (b, a)

        raise RuntimeError('No common tangent found')

    # 分別找出上公切線與下公切線
    return bridge(upper), bridge(lower)

def make_single_site_diagram(site):
    """
    建立只有一個生成點的 Voronoi 子圖。
    單點不需要分界線，凸包就是該點本身。
    """

    # Diagram(生成點列表, Voronoi 邊列表, 凸包頂點列表)
    return Diagram([site], [], [site])


def _bisector(a, b):
    """
    計算兩個生成點的垂直平分線。

    回傳：
        mx, my：兩點的中點座標
        dx, dy：垂直平分線的方向向量

    Time Complexity：O(1)。
    """

    ax, ay = _xy(a)
    bx, by = _xy(b)

    # 前兩項為中點座標，後兩項為垂直方向向量
    return (ax+bx)/2, (ay+by)/2, ay-by, bx-ax


def perpendicular_bisector_line(a, b):
    """
    將兩點的垂直平分線表示為一般式 Ax + By = C。
    回傳係數 (A, B, C)。

    Time Complexity：O(1)。
    """

    ax, ay = _xy(a)
    bx, by = _xy(b)

    # 根據兩點等距條件，計算直線方程式的係數
    return bx-ax, by-ay, (bx*bx+by*by-ax*ax-ay*ay)/2


def _point_at(a, b, t):
    """
    根據參數 t，取得垂直平分線上的指定位置。

    Time Complexity：O(1)。
    """

    # 取得平分線的中點及方向向量
    mx, my, dx, dy = _bisector(a, b)

    # 從中點沿著方向向量移動 t 倍的距離向量
    return mx+t*dx, my+t*dy


def _restrict_interval(a, b, lo, hi, competitors):
    """
    根據其他競爭點，修剪目前 Voronoi 邊的有效範圍。

    a、b：決定這條 Voronoi 邊的兩個生成點。
    lo、hi：目前邊的參數下界與上界。
    competitors：需要比較的競爭點。

    如果整條邊都失效，回傳 None。
    否則回傳修剪後的 (lo, hi)。

    Time Complexity：O(k)，k 為競爭點數量。
    """

    # 取得垂直平分線的中點與方向向量
    mx, my, dx, dy = _bisector(a, b)

    ax, ay = _xy(a)

    # 逐一檢查其他競爭點
    for s in competitors:

        # a、b 已經決定這條邊，不需要再次比較
        if s == a or s == b:
            continue

        sx, sy = _xy(s)

        # 從生成點 a 指向競爭點 s 的向量
        vx, vy = sx-ax, sy-ay

        # 將距離限制轉換為 slope * t <= bound
        slope = 2*(vx*dx+vy*dy)
        bound = sx*sx+sy*sy-ax*ax-ay*ay-2*(vx*mx+vy*my)

        # slope 為 0，代表整條線的判斷結果相同
        if slope == 0:

            # 條件不成立，整條邊失效
            if bound < 0:
                return None

        else:

            # 計算有效區域與無效區域的分界位置
            t = bound/slope

            if slope > 0:

                # t 必須小於等於分界值，因此縮小上界
                hi = t if hi is None else min(hi, t)

            else:

                # t 必須大於等於分界值，因此提高下界
                lo = t if lo is None else max(lo, t)

        # 上下界重疊或交錯，代表沒有有效的線段
        if lo is not None and hi is not None and lo >= hi:
            return None

    # 回傳所有競爭點限制下的有效區間
    return lo, hi


@dataclass(frozen=True)
class _SweepEdge:
    """
    保存 Voronoi 邊在掃描座標 (u, v) 中的資訊，
    供 Hyperplane tracing 使用。
    """

    # 原本的 Voronoi 邊
    edge: VoronoiEdge

    # 這條邊在掃描方向 v 上的有效範圍
    lo: Optional[Fraction]
    hi: Optional[Fraction]

    # 掃描座標中的斜率與截距
    slope: Fraction
    intercept: Fraction

    def u_at(self, v):
        """給定掃描高度 v，計算這條邊對應的水平位置 u。"""

        return self.slope*v+self.intercept


def _sweep_delta(sites):
    """
    計算掃描座標的傾斜量 delta。

    透過座標轉換：
        u = x + delta * y
        v = y - delta * x

    讓原本已排序的不同生成點，
    在新的 u 座標中仍然保持嚴格遞增。

    Time Complexity：O(n)。
    """

    # 初始化傾斜量
    delta = Fraction(1)

    # 逐一比較排序後的相鄰生成點
    for a, b in zip(sites, sites[1:]):

        ax, ay = _xy(a); bx, by = _xy(b)

        # 如果後一個點的 x 增加，但 y 減少，
        # delta 過大可能使轉換後的 u 順序顛倒
        if bx > ax and by < ay:

            # 限制 delta 的大小，確保轉換後仍維持原本順序
            # 除以 2 是為了保留安全餘量，避免兩點的 u 相同
            delta = min(delta, (bx-ax)/(2*(ay-by)))

    return delta


def _sweep_line(a, b, delta):
    """把站點對的平分線換成掃描座標，回傳 (v0,dv,slope,intercept)。

    v0 是中點的 v，dv 是 t 每增加 1 時 v 的變化量；
    線可寫成 u=slope*v+intercept。delta 讓 dv>0，
    因此 HP 沿線追蹤時只需往較大的 v 前進；不成立就報錯。O(1)。
    """

    # 取得原本的中點與垂直方向
    mx, my, dx, dy = _bisector(a, b)

    # 轉換中點
    u0, v0 = mx+delta*my, my-delta*mx

    # 轉換方向向量
    du, dv = dx+delta*dy, dy-delta*dx

    # 確保掃描方向持續向前
    if dv <= 0:
        raise RuntimeError('Non-monotone bisector')

    # 計算直線斜率與截距
    slope = du/dv
    return v0, dv, slope, u0-slope*v0


class _CellChains:
    """
    整理每個 Voronoi cell 的左右邊界，方便 HP 尋找下一個交點。

    chains：依照掃描方向排列的邊界。
    cursor：記錄目前掃描到哪一條邊。

    HP 持續向下移動，因此 cursor 不需要回頭，
    避免每次尋找交點時重新檢查所有 Voronoi 邊。
    """

    def __init__(self, diagram, delta):
        """
        建立每個 cell 的左右邊界鏈。
        透過相同的起點與終點，將相鄰的邊依序串接。

        時間複雜度：平均 O(n+m)，n 為點數，m 為邊數。
        """

        # 每個生成點各自保存左側與右側的邊界
        raw = {p: [[], []] for p in diagram.sites}

        for edge in diagram.voronoi_edges:

            # 將原本的 Voronoi 邊轉換成掃描座標
            v0, dv, slope, intercept = _sweep_line(
                edge.site1, edge.site2, delta
            )

            # 將原本的 t 區間轉換成 v 區間
            rec = _SweepEdge(
                edge,
                None if edge.lo is None else v0+dv*edge.lo,
                None if edge.hi is None else v0+dv*edge.hi,
                slope,
                intercept
            )

            # 同一條邊是左側生成點的右邊界，
            # 同時也是右側生成點的左邊界
            raw[edge.site1][1].append(rec)
            raw[edge.site2][0].append(rec)

        self.chains = {}
        self.cursor = {}

        for site, sides in raw.items():
            for side, records in enumerate(sides):

                # 用生成點與邊界方向識別一條鏈
                key = site, side
                self.cursor[key] = 0

                if not records:
                    self.chains[key] = []
                    continue

                # 建立起點索引，方便直接找到下一條相接的邊
                by_start = {r.lo: r for r in records}
                finite_ends = {
                    r.hi for r in records if r.hi is not None
                }

                # 找出沒有前一條邊與它相接的邊，作為鏈的起點
                first = next(
                    (r for r in records
                     if r.lo is None or r.lo not in finite_ends),
                    None
                )

                chain = []
                rec = first

                # 沿著每條邊的終點尋找下一條邊
                while rec is not None:
                    chain.append(rec)

                    # 無限延伸代表已經到達鏈的最後一條邊
                    if rec.hi is None:
                        break

                    rec = by_start.get(rec.hi)

                    # 防止邊界錯誤造成無限迴圈
                    if len(chain) > len(records):
                        raise RuntimeError('Invalid cell-chain cycle')

                # 確認所有邊都成功串接
                if len(chain) != len(records):
                    raise RuntimeError('Disconnected cell boundary chain')

                self.chains[key] = chain

    def advance(self, key, v):
        """
        將 cursor 移動到目前掃描高度所對應的邊。

        已經走過的邊不需要再次檢查，
        因此整個追蹤過程中，cursor 的移動次數不超過鏈長。
        """
        chain = self.chains[key]
        i = self.cursor[key]

        if v is not None:

            # 跳過已經在目前掃描高度之前結束的邊
            while (
                i < len(chain)
                and chain[i].hi is not None
                and chain[i].hi <= v
            ):
                i += 1

        # 記住目前位置，下次從這裡繼續掃描
        self.cursor[key] = i

        return chain, i

    def active_edges(self, site, v):
        """
        找出目前生成點的 cell 在高度 v 對應的左右邊界。

        HP 下一個交點只可能出現在目前 cell 的邊界，
        因此最多只需要提供兩條候選邊。
        """

        for side in (0, 1):
            chain, i = self.advance((site, side), v)

            if i < len(chain):
                rec = chain[i]

                # 確認目前掃描位置確實位於該邊的有效範圍
                if rec.lo is not None and (
                    v is None or rec.lo > v
                ):
                    raise RuntimeError(
                        'Active generator is outside its cell'
                    )

                yield rec

    def tied_sites(self, site, u, v):
        """
        找出所有與目前交點等距的子圖生成點。

        當多條 Voronoi 邊交於同一點時，
        不能只切換一個生成點，否則可能選錯 HP 的下一段。

        使用 Stack 搜尋相鄰生成點，並避免在同一次搜尋中重複拜訪。
        """

        seen = {site}
        stack = [site]

        while stack:
            p = stack.pop()

            for side in (0, 1):
                chain, i = self.advance((p, side), v)

                # 檢查剛走完的邊與目前所在的邊
                # 因為兩者可能在交點處相接
                for j in (i-1, i):

                    if not 0 <= j < len(chain):
                        continue

                    rec = chain[j]

                    # 確認這條邊確實經過目前的交點
                    if (
                        (rec.lo is not None and v < rec.lo)
                        or (rec.hi is not None and v > rec.hi)
                        or rec.u_at(v) != u
                    ):
                        continue

                    # 取得這條邊另一側的生成點
                    e = rec.edge
                    q = e.site2 if e.site1 == p else e.site1

                    # 將尚未檢查的等距生成點加入搜尋
                    if q not in seen:
                        seen.add(q)
                        stack.append(q)

        # 回傳所有找到的等距生成點
        return seen


def _outgoing_pair(tied_left, tied_right, u, v, delta):
    """
    從交點的所有等距生成點中，
    選出下一段 HP 所使用的左右生成點。

    當多個生成點共圓時，需要比較它們相對於交點的方向，
    找出能讓 HP 繼續向下延伸的生成點組合。

    不需要進行角度排序，只需找出符合條件的角度極值。
    時間複雜度：O(L+R)，L、R 為左右等距生成點數量。
    """

    def vector(p):
        # 計算從目前交點指向生成點的向量
        x, y = _xy(p)
        return x+delta*y-u, y-delta*x-v

    def before(a, b, left):
        # 比較兩個生成點相對於交點的角度
        ax, ay = vector(a)
        bx, by = vector(b)

        # 先判斷向量位於哪個半圓，
        # 避免直接計算角度產生浮點數誤差
        if left:
            ha = 0 if ay > 0 or (ay == 0 and ax >= 0) else 1
            hb = 0 if by > 0 or (by == 0 and bx >= 0) else 1
        else:
            ha = 0 if ay < 0 or (ay == 0 and ax > 0) else 1
            hb = 0 if by < 0 or (by == 0 and bx > 0) else 1

        # 位於不同半圓時，直接依半圓順序比較
        if ha != hb:
            return ha < hb

        # 位於相同半圓時，利用叉積比較角度先後
        return ax*by-ay*bx > 0

    # 從左側等距生成點中找出角度最小的候選點
    left = next(iter(tied_left))

    for p in tied_left:
        if before(p, left, True):
            left = p

    # 從右側等距生成點中找出角度最大的候選點
    right = next(iter(tied_right))

    for p in tied_right:
        if before(right, p, False):
            right = p

    # 回傳下一段 HP 使用的左右生成點
    return left, right


def trace_hyperplane(left, right, upper_tangent, lower_tangent):
    """
    建立左右 Voronoi Diagram 的分界線（HP）。

    從上公切線的生成點組合開始，沿著垂直平分線向下掃描。
    每次碰到左側或右側 cell 的邊界，就更新生成點組合，
    並重新計算下一段垂直平分線，直到抵達下公切線。

    回傳：組成完整 HP 的 VoronoiEdge 列表。

    時間複雜度：O(n+m+h+T)
    n：生成點數量
    m：左右子圖的邊數
    h：HP 的線段數量
    T：所有交點的等距生成點搜尋總量

    一般情況下可達 O(n)，但特殊退化情況仍需考慮 T 的成本。
    """

    # 決定座標傾斜量，讓 HP 可以沿固定方向掃描
    delta = _sweep_delta(left.sites+right.sites)

    # 建立左右子圖的 cell 邊界鏈
    lc, rc = _CellChains(left, delta), _CellChains(right, delta)

    # 從上公切線所對應的生成點組合開始
    pair = upper_tangent

    hp = []         # 儲存已完成的 HP 線段
    visited = set() # 記錄已處理過的生成點組合
    sweep = None    # 目前掃描高度
    start = None    # 目前 HP 線段的起始高度

    while True:

        # 避免重複處理相同的生成點組合，造成無限迴圈
        if pair in visited:
            raise RuntimeError('Hyperplane trace repeated a pair')

        visited.add(pair)

        # 取得目前左側與右側的生成點
        a, b = pair

        # 建立目前兩個生成點的垂直平分線
        v0, dv, slope, intercept = _sweep_line(a, b, delta)

        # 將上一個交點轉換成目前平分線的起始參數 t
        # 確保前後兩段 HP 能夠正確接在一起
        lo = None if start is None else (start-v0)/dv

        while True:

            # 只檢查目前左右 cell 的邊界，
            # 每個 cell 最多兩條，因此最多四條候選邊
            active = list(lc.active_edges(a, sweep)) + \
                     list(rc.active_edges(b, sweep))

            # 找出目前候選邊中最早結束的位置，
            # 作為本次掃描範圍的終點
            ends = [r.hi for r in active if r.hi is not None]
            slab_end = min(ends) if ends else None

            # 儲存目前掃描範圍內的有效交點
            hits = []

            for rec in active:

                # 平行或重合的直線沒有唯一交點
                if slope == rec.slope:
                    continue

                # 聯立 HP 與 cell 邊界的直線方程式，
                # 求出兩條線相交時的掃描高度 v
                v = (rec.intercept-intercept)/(slope-rec.slope)

                # 交點必須位於目前掃描位置的前方，
                # 且不能超出本次掃描範圍
                if (
                    (sweep is None or v > sweep)
                    and (slab_end is None or v <= slab_end)
                ):
                    hits.append(v)

            if hits:

                # 找出 HP 最先碰到的 cell 邊界
                hit = min(hits)

                # 將交點高度轉換成線段的結束參數 t
                hi = (hit-v0)/dv

                # 保存目前生成點組合所形成的 HP 線段
                hp.append(VoronoiEdge(a, b, lo, hi))

                # 計算交點的另一個掃描座標
                u = slope*hit+intercept

                # 找出交點處所有等距的生成點，
                # 再選擇下一段 HP 應使用的左右生成點
                pair = _outgoing_pair(
                    lc.tied_sites(a,u,hit),
                    rc.tied_sites(b,u,hit),
                    u,hit,delta
                )

                # 下一段 HP 從目前交點繼續往下走
                start = sweep = hit

                # 離開內層迴圈，重新計算新生成點組合的平分線
                break

            if slab_end is None:

                # 下方已經沒有其他有限邊界端點，
                # 此時應該已經抵達下公切線
                if pair != lower_tangent:
                    raise RuntimeError(
                        'Hyperplane did not reach lower tangent'
                    )

                # 加入最後一段無限延伸的射線
                hp.append(VoronoiEdge(a,b,lo,None))

                # HP 追蹤完成
                return hp

            # 目前掃描區間沒有交點，
            # 移動到下一個邊界端點並繼續尋找，
            # 此時不需要更換生成點組合
            sweep = slab_end


def _trim_diagram_edges(diagram, opposing_sites):
    """
    修剪子圖中不再合法的 Voronoi 邊。

    逐一檢查原本的邊是否受到另一側生成點影響，
    保留有效的部分，完全失效的邊則直接刪除。

    時間複雜度：O(m*k)
    m 為子圖邊數，k 為對側競爭點數量。
    最壞情況為 O(n²)。
    """
    trimmed = []

    for e in diagram.voronoi_edges:

        # 計算這條邊受到對側生成點影響後的有效範圍
        interval = _restrict_interval(
            e.site1, e.site2, e.lo, e.hi, opposing_sites
        )

        # 如果仍有有效區間，就保留修剪後的邊
        if interval is not None:
            trimmed.append(VoronoiEdge(e.site1, e.site2, *interval))

    return trimmed


def trim_left_diagram(diagram, hyperplane):
    """
    修剪左側 Voronoi Diagram。

    只取出 HP 上出現的右側生成點作為競爭點，
    不需要檢查右側所有生成點。
    """

    # 取出 HP 的右側生成點，去除重複並保留原本順序
    opposing = list(dict.fromkeys(e.site2 for e in hyperplane))

    return _trim_diagram_edges(diagram, opposing)


def trim_right_diagram(diagram, hyperplane):
    """
    修剪右側 Voronoi Diagram。
    使用 HP 上出現的左側生成點作為競爭點。
    """
    opposing = list(dict.fromkeys(e.site1 for e in hyperplane))

    return _trim_diagram_edges(diagram, opposing)


def combine_merged_diagram(
    left, right, trimmed_left, hyperplane, trimmed_right
):
    """
    建立合併完成的 Voronoi Diagram。

    最終結果 = 修剪後的左子圖 + HP + 修剪後的右子圖。

    同時建立合併後的凸包，供下一層遞迴及 GUI 顯示使用。
    時間複雜度：O(n)，假設輸出邊數為 O(n)。
    """

    # 左右點集原本已排序，可以直接接合
    sites = left.sites + right.sites

    return Diagram(
        sites,
        trimmed_left + hyperplane + trimmed_right,
        convex_hull(sites)
    )


def _merge_stages(left, right):
    """
    將 Merge 分成三個階段，讓 GUI 可以逐步顯示。

    BEFORE_MERGE：顯示左右子圖及凸包。
    SHOW_HP：顯示左右子圖之間的分界線。
    AFTER_MERGE：顯示修剪完成的子圖及新凸包。

    yield 會暫停函式，等待下一次 Step-by-Step 操作，
    再從原本暫停的位置繼續執行。

    整體複雜度包含切線、HP 追蹤及修剪成本。
    其中修剪最壞為 O(n²)，因此不能宣稱整個 Merge 為 O(n)。
    """

    # 階段一：先顯示尚未合併的左右子圖
    yield StepEvent(
        'BEFORE_MERGE', left=left, right=right
    )

    # 找出 HP 起始與終止的生成點組合
    upper, lower = _common_tangents(left.sites, right.sites)

    # 從上公切線追蹤至下公切線，建立完整 HP
    hp = trace_hyperplane(left, right, upper, lower)

    # 階段二：顯示 HP，此時尚未修剪左右子圖
    yield StepEvent(
        'SHOW_HP', left=left, right=right, hyperplane=hp
    )

    # 移除左右子圖中不再合法的邊
    trimmed_left = trim_left_diagram(left, hp)
    trimmed_right = trim_right_diagram(right, hp)

    # 將保留下來的邊與 HP 合併
    merged = combine_merged_diagram(
        left, right, trimmed_left, hp, trimmed_right
    )

    # 階段三：顯示合併完成的結果
    yield StepEvent(
        'AFTER_MERGE',
        left=left,
        right=right,
        merged=merged,
        hyperplane=hp
    )

    # 將合併結果交給上一層遞迴使用
    return merged, hp


def _finish(iterator, events=None):
    """
    一次執行完生成器中的所有步驟，不需要手動按下一步。

    如果有傳入 events，就將每個步驟記錄下來。
    最後回傳生成器的執行結果。
    """

    while True:
        try:
            # 繼續執行，直到下一個 yield
            event = next(iterator)

        except StopIteration as stop:

            # 生成器已完成，取得其 return 的結果
            return stop.value

        # 有需要時才保存中間事件
        if events is not None:
            events.append(event)


def merge_diagrams_with_debug(left, right):
    """
    一次完成左右子圖的合併。
    回傳合併後的 Diagram，以及實際使用的 HP。
    """
    return _finish(_merge_stages(left, right))


def merge_diagrams(left, right):
    """只取得合併完成的 Diagram，不額外回傳 HP。"""
    return merge_diagrams_with_debug(left, right)[0]


def _sorted_unique(points):
    """
    移除重複點，並依照 x 座標排序。
    若 x 相同，再依照 y 座標排序。

    只在演算法開始時排序一次，之後遞迴切出的左右點集
    仍然維持排序，因此不需要每層重新排序。

    這讓後續凸包與共同切線可以直接使用線性掃描。

    時間複雜度：O(n log n)。
    """
    return sorted(set(points))


def _divide_events(points, steps):
    """
    使用 Divide-and-Conquer 遞迴建立 Voronoi Diagram。

    只有一個點時直接建立子圖；
    否則將點分成左右兩組，分別求解後再合併。

    yield 用來暫停目前步驟，讓 GUI 逐步顯示演算法過程。

    若每次 Merge 為 O(n)，整體分治為 O(n log n)。
    但目前 Trimming 最壞為 O(n²)，因此不能保證整體為 O(n log n)。
    """

    # Base Case：只有一個點，不需要建立 Voronoi 邊
    if len(points) == 1:
        diagram = make_single_site_diagram(points[0])
        yield StepEvent('SHOW_POINT', point=points[0], merged=diagram)
        return diagram

    # 將點平均分成左右兩組，奇數時左邊多一個點
    mid = (len(points)+1)//2
    left_points, right_points = points[:mid], points[mid:]

    # 暫停並顯示目前 Divide 的結果
    yield StepEvent('DIVIDE', left_points=left_points, right_points=right_points)

    # 先完整求解左側子圖，再求解右側子圖
    # yield from 會將子問題的每個步驟傳給 GUI
    left = yield from _divide_events(left_points, steps)
    right = yield from _divide_events(right_points, steps)

    # 左右子圖完成後，進行 HP 追蹤、修剪與合併
    merged, hp = yield from _merge_stages(left, right)

    # 保存這次合併的結果
    steps.append(MergeStep(left, right, merged, hp))

    # 回傳完成的子圖，供上一層遞迴使用
    return merged


def divide_and_conquer(points, steps, events=None):
    """
    執行完整的分治演算法。

    Run 與 Step-by-Step 共用同一套遞迴邏輯，
    避免兩種執行模式產生不同結果。
    """
    return _finish(_divide_events(points, steps), events) if points else None


def compute_voronoi(points):
    """
    Voronoi 演算法的主要入口。

    整理輸入點後執行 Divide-and-Conquer，
    回傳最終子圖與所有 Merge 紀錄。
    """

    # 去除重複點並排序
    points = _sorted_unique(points)

    # 儲存每次合併的結果
    steps = []

    return divide_and_conquer(points, steps), steps


def build_step_events(points):
    """
    執行完整演算法並收集所有 StepEvent，
    方便檢查逐步執行順序與最終結果。
    """
    points = _sorted_unique(points)
    events = []

    return divide_and_conquer(points, [], events), events


def canonical_segment(a, b):
    """
    統一線段端點的排列順序，避免 AB 和 BA 被視為不同線段。
    """
    return (a, b) if a <= b else (b, a)


def segment_key(a, b):
    """
    將線段座標轉換成固定格式的識別鍵。

    四捨五入至小數第八位，避免微小浮點誤差
    造成相同線段被判斷成不同線段。
    """
    a, b = canonical_segment(a, b)

    return round(a.x, 8), round(a.y, 8), round(b.x, 8), round(b.y, 8)


def visible_edge(edge):
    """
    將 Voronoi 邊裁切至畫布範圍。

    原本的邊可能是無限直線或射線，
    因此需要計算實際能顯示在畫布上的部分。

    此操作只影響繪圖與輸出，不會修改原本的 Voronoi 幾何資訊。

    時間複雜度：O(1)。
    """

    # 取得原本垂直平分線的位置與方向
    a, b = edge.site1, edge.site2
    mx, my, dx, dy = _bisector(a, b)
    lo, hi = edge.lo, edge.hi

    # 分別利用畫布的 x、y 範圍限制線段
    for m, d, limit in (
        (mx, dx, CANVAS_WIDTH),
        (my, dy, CANVAS_HEIGHT)
    ):

        # 如果此方向沒有移動量，
        # 只需判斷固定座標是否位於畫布內
        if d == 0:
            if not 0 <= m <= limit:
                return None
            continue

        # 計算直線與畫布兩側邊界的交點參數
        t1, t2 = sorted((-m/d, (limit-m)/d))

        # 保留原本線段與畫布範圍重疊的部分
        lo = t1 if lo is None else max(lo, t1)
        hi = t2 if hi is None else min(hi, t2)

        # 沒有有效區間，代表畫布內沒有可顯示的線段
        if lo is not None and hi is not None and lo >= hi:
            return None

    # 將裁切後的參數轉換成實際端點座標
    x1, y1 = _point_at(a, b, lo)
    x2, y2 = _point_at(a, b, hi)

    # GUI 使用浮點座標繪圖，並統一端點排列順序
    start, end = canonical_segment(
        Point(float(x1), float(y1)),
        Point(float(x2), float(y2))
    )

    return Segment(start, end)


def diagram_edges(diagram):
    """
    將 Diagram 中的所有 Voronoi 邊轉換成可繪製的線段。

    移除畫布外不可見的邊，並將結果排序。
    時間複雜度：O(e log e)，e 為原本的邊數。
    """

    if diagram is None:
        return []

    # 將所有邊裁切至畫布
    edges = [visible_edge(e) for e in diagram.voronoi_edges]

    # 排除不可見的邊，統一輸出順序
    return sorted(
        (e for e in edges if e is not None),
        key=lambda e: (e.start, e.end)
    )


def read_test_file(path):
    """
    讀取包含多組測資的輸入檔案。

    每組測資先讀取點數 n，再讀取 n 組座標。
    遇到 0 時停止解析，忽略後面的資料。

    回傳所有測資，讓 GUI 可以透過 Next Dataset 逐筆切換。
    時間複雜度與檔案長度成正比。
    """

    tokens = []

    # 讀取檔案，忽略註解與空白
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            tokens.extend(line.split("#", 1)[0].split())

    datasets = []
    i = 0

    while i < len(tokens):

        # 取得目前這組測資的點數
        n = int(tokens[i]); i += 1

        # 0 代表所有測資已結束
        if n == 0:
            break

        # 檢查點數與剩餘座標數量是否合法
        if n < 0 or i + 2*n > len(tokens):
            raise ValueError("Invalid or incomplete dataset.")

        points = []

        # 讀取目前測資的 n 組 x、y 座標
        for _ in range(n):
            x, y = float(tokens[i]), float(tokens[i+1]); i += 2

            # 排除無限大或 NaN 等無效座標
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Coordinates must be finite.")

            points.append(Point(x, y))

        # 保存完整的一組測資
        datasets.append(points)

    return datasets


def clean_output_number(value: float):
    """
    整理輸出的座標格式。

    接近整數時直接輸出整數，
    其他數值則保留至小數第三位。
    """
    rounded = round(value)

    # 避免浮點誤差造成不必要的小數
    if abs(value - rounded) < 1e-5:
        return int(rounded)

    return round(value, 3)


def save_result_file(
    path: str,
    points: List[Point],
    diagram: Diagram
):
    """
    將 Voronoi Diagram 的結果儲存成文字檔。

    P：生成點，格式為 P x y。
    E：Voronoi 邊，格式為 E x1 y1 x2 y2。

    點與線段皆按照座標排序，使輸出格式保持一致。
    """

    # 移除重複點，依照 x、y 座標排序
    unique_points = sorted(
        set(points),
        key=lambda p: (
            p.x,
            p.y
        )
    )

    # 取得畫布範圍內可顯示的 Voronoi 線段
    edges = diagram_edges(diagram)

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        # 先將所有生成點寫入檔案
        for p in unique_points:

            x = clean_output_number(p.x)
            y = clean_output_number(p.y)

            f.write(
                f"P {x} {y}\n"
            )

        output_edges = []

        for edge in edges:

            # 統一線段起點與終點的排列順序
            a, b = canonical_segment(
                edge.start,
                edge.end
            )

            # 整理端點座標的輸出格式
            output_edges.append(
                (
                    clean_output_number(a.x),
                    clean_output_number(a.y),
                    clean_output_number(b.x),
                    clean_output_number(b.y),
                )
            )

        # 依照起點及終點座標排序
        output_edges.sort(
            key=lambda e: (
                float(e[0]),
                float(e[1]),
                float(e[2]),
                float(e[3])
            )
        )

        # 將所有 Voronoi 線段寫入檔案
        for x1, y1, x2, y2 in output_edges:

            f.write(
                f"E {x1} {y1} {x2} {y2}\n"
            )


def read_result_file(path: str):
    """
    讀取已經儲存的 Voronoi 結果檔。

    根據每行開頭的 P 或 E，分別還原生成點與線段。
    直接使用檔案中的座標繪圖，不需要重新執行演算法。

    回傳：生成點列表、線段列表。
    """

    points = []
    edges = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            # 忽略空白行
            if not line:
                continue

            parts = line.split()

            if not parts:
                continue

            # P 代表生成點，讀取 x、y 座標
            if parts[0] == "P" and len(parts) >= 3:

                points.append(
                    Point(
                        float(parts[1]),
                        float(parts[2])
                    )
                )

            # E 代表 Voronoi 線段，讀取兩個端點
            elif parts[0] == "E" and len(parts) >= 5:

                a = Point(
                    float(parts[1]),
                    float(parts[2])
                )

                b = Point(
                    float(parts[3]),
                    float(parts[4])
                )

                # 將兩個端點組成可供 GUI 繪製的線段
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
        """初始化畫布，建立繪圖及逐步執行所需的資料。"""

        # 初始化 PyQt6 的 QWidget
        super().__init__()

        # 設定畫布大小與背景顏色
        self.setFixedSize(
            CANVAS_WIDTH,
            CANVAS_HEIGHT
        )

        self.setStyleSheet(
            "background-color: white;"
        )

        # 原始輸入點
        self.points: List[Point] = []

        # Run 完成後或讀取結果檔時顯示的線段
        self.final_edges: List[Segment] = []

        # 逐步模式中已處理的點與已完成的子圖線段
        self.step_display_points: Optional[List[Point]] = None
        self.completed_step_edges: List[Segment] = []

        # 合併前的左右子圖與綠色分界線
        self.left_edges: List[Segment] = []
        self.right_edges: List[Segment] = []
        self.hyperplane_edges: List[Segment] = []

        # 目前處理的左右點集，用於顏色區分
        self.left_points = []
        self.right_points = []

        # 合併前的左右凸包與合併後的凸包
        self.left_hull = []
        self.right_hull = []
        self.merged_hull = []

        # 目前處理的單點，以橘色顯示
        self.active_point = None

        # Divide 時垂直分割線的 x 座標
        self.divide_x = None

        # 是否正在顯示結果檔，若為 True 則禁止滑鼠新增點
        self.result_file_mode = False


    def clear_overlays(self):
        """
        清除目前步驟的暫時圖層。

        保留原始輸入點與已完成的子圖，
        避免切換下一步時，之前完成的結果消失。
        """

        # 清除目前合併的線段
        self.left_edges = []
        self.right_edges = []
        self.hyperplane_edges = []

        # 清除左右點集的顏色標記
        self.left_points = []
        self.right_points = []

        # 清除凸包
        self.left_hull = []
        self.right_hull = []
        self.merged_hull = []

        # 清除單點與分割線的提示
        self.active_point = None
        self.divide_x = None

    def mousePressEvent(self, event):
        """
        處理滑鼠點擊事件，將點擊位置加入生成點列表。
        新增點後，清除舊的計算結果並重新繪製畫布。
        """

        # 結果檔顯示模式下，不允許新增點
        if self.result_file_mode:
            return

        # 只接受滑鼠左鍵
        if event.button() != Qt.MouseButton.LeftButton:
            return

        # 取得滑鼠點擊的座標
        position = event.position()

        point = Point(
            position.x(),
            position.y()
        )

        # 若與現有點的距離小於 2 像素，則不加入
        for p in self.points:

            if distance(p, point) < 2:
                return

        self.points.append(point)

        # 新增點後，原本的 Voronoi 計算結果已不再適用
        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []
        self.left_edges = []
        self.right_edges = []
        self.clear_overlays()

        # 發送訊號，通知主視窗重設演算法狀態
        self.points_changed.emit()

        # 要求 Qt 重新繪製畫布
        self.update()


    def paintEvent(self, event):
        """
        根據目前保存的資料繪製 Voronoi Diagram。

        黑色：已完成的 Voronoi Diagram
        藍色：左側點集與子圖
        紅色：右側點集與子圖
        綠色：Hyperplane
        藍紅虛線：合併前的左右凸包
        紫色虛線：合併後的凸包
        橘色點：目前處理的單點
        灰色點：尚未處理的點

        此函式只負責繪圖，不進行 Voronoi 幾何計算。
        """

        # 建立 Qt 繪圖工具
        painter = QPainter(self)

        # 強制使用白色背景，避免受到系統深色模式影響
        painter.fillRect(self.rect(), QColor(255, 255, 255))

        # 開啟抗鋸齒，使線條與圓點更加平滑
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 繪製畫布外框
        painter.setPen(QPen(QColor(150, 150, 150), 1))
        painter.drawRect(0, 0, CANVAS_WIDTH-1, CANVAS_HEIGHT-1)

        # 定義各種圖層使用的顏色
        blue, red = QColor(40, 90, 220), QColor(220, 50, 50)
        green, purple = QColor(0, 155, 75), QColor(145, 45, 170)
        black, gray = QColor(20, 20, 20), QColor(165, 165, 165)


        def line(a, b):
            """連接兩個端點，畫出一條線段。"""
            painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))


        def edges(items, color, width=2):
            """使用指定的顏色與粗細，繪製一組 Voronoi 邊。"""
            painter.setPen(QPen(color, width))

            for e in items:
                line(e.start, e.end)


        def hull(items, color):
            """根據凸包的頂點數量，以虛線繪製凸包。"""

            pen = QPen(color, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            # 一個點：使用圓圈標示凸包
            if len(items) == 1:
                p = items[0]
                painter.drawEllipse(QPointF(p.x, p.y), 9, 9)

            # 兩個點：直接連成一條線
            elif len(items) == 2:
                line(*items)

            # 三個以上的點：依序連接，最後接回第一個點
            elif len(items) > 2:
                for a, b in zip(items, items[1:] + items[:1]):
                    line(a, b)


        # 顯示 Divide 階段的垂直分割線
        if self.divide_x is not None:
            painter.setPen(QPen(gray, 1, Qt.PenStyle.DashLine))
            line(Point(self.divide_x, 0), Point(self.divide_x, CANVAS_HEIGHT))

        # 先繪製已完成的子圖與最終結果
        edges(self.completed_step_edges, black)
        edges(self.final_edges, black)

        # 繪製目前正在合併的左右子圖
        edges(self.left_edges, blue)
        edges(self.right_edges, red)

        # 繪製合併前後的凸包
        hull(self.left_hull, blue)
        hull(self.right_hull, red)
        hull(self.merged_hull, purple)

        # 使用較粗的綠線顯示 HP，使分界線更加清楚
        edges(self.hyperplane_edges, green, 3)

        # 將點集轉成 set，方便判斷每個點屬於哪一組
        left, right = set(self.left_points), set(self.right_points)

        # 逐步模式使用已處理的點，一般模式則使用全部輸入點
        shown = set(self.step_display_points) if self.step_display_points is not None else set(self.points)

        # 合併所有需要顯示的點，避免重複繪製
        for p in sorted(set(self.points) | shown | left | right):

            # 依照目前處理狀態決定點的顏色
            # 優先順序：單點 > 左側 > 右側 > 已處理 > 尚未處理
            color = (QColor(205, 120, 0) if p == self.active_point else
                     blue if p in left else red if p in right else black if p in shown else gray)

            painter.setPen(QPen(color, 1))
            painter.setBrush(color)

            # 最後繪製生成點，避免被其他線條遮住
            painter.drawEllipse(QPointF(p.x, p.y), 4, 4)

    def clear_all(self):
        """清空整個畫布，恢復到可以重新輸入點的初始狀態。"""

        # 清除所有原始輸入點
        self.points = []

        # 清除計算結果與逐步執行的紀錄
        self.final_edges = []
        self.step_display_points = None
        self.completed_step_edges = []

        # 清除左右子圖及其他暫時圖層
        self.left_edges = []
        self.right_edges = []
        self.clear_overlays()

        # 解除結果檔顯示模式，允許重新使用滑鼠輸入點
        self.result_file_mode = False

        # 重新繪製空白畫布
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
        """初始化主視窗、操作按鈕及演算法執行狀態。"""

        super().__init__()

        self.setWindowTitle(
            "Divide-and-Conquer Voronoi Diagram"
        )

        # 建立負責接收輸入點及繪圖的畫布
        self.canvas = VoronoiCanvas()

        # 保存所有測資與目前測資的索引
        # -1 代表尚未載入測資
        self.datasets: List[List[Point]] = []
        self.dataset_index = -1

        # 保存最終 Voronoi Diagram
        self.current_diagram = None

        # 保存每次 Merge 的紀錄
        self.steps: List[MergeStep] = []

        # Step-by-Step 的執行狀態
        self.step_iterator = None  # 負責逐步執行演算法的生成器
        self.total_events = 0      # 總步驟數
        self.event_index = 0       # 目前執行到第幾步

        # 保存已完成、但尚未被上一層 Merge 取代的子圖
        # 使用生成點集合（frozenset）識別不同子圖
        self.completed_step_diagrams: Dict[frozenset, Diagram] = {}

        # 建立各項功能按鈕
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

        # 顯示目前操作提示與執行進度
        self.status_label = QLabel(
            "Click canvas to add points."
        )

        # 將每個按鈕的點擊事件連接到對應函式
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

        # 畫布新增點時，通知主視窗清除舊的計算結果
        self.canvas.points_changed.connect(
            self.input_points_changed
        )

        # 將所有按鈕水平排列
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

        # 將按鈕區、畫布及狀態文字由上往下排列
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

        # 顯示各種顏色及線條代表的意義
        legend = QLabel("<font color='#285adc'>Blue: left</font> | "
                        "<font color='#dc3232'>Red: right</font> | "
                        "<font color='#009b4b'>Green: HP</font> | "
                        "<font color='#912daa'>Purple dashed: merged hull</font> | "
                        "Dashed blue/red: child hulls | Orange: active base case | Gray: pending")

        # 文字過長時自動換行
        legend.setWordWrap(True)
        layout.addWidget(legend)

        # 建立容器，放入所有 GUI 元件
        container = QWidget()

        container.setLayout(
            layout
        )

        # 將容器設定為主視窗的主要內容
        self.setCentralWidget(
            container
        )

    def prepare_algorithm(self):
        """
        初始化 Step-by-Step 模式。

        整理輸入點並建立分治生成器，
        此時尚未執行演算法，等待使用者按下按鈕才繼續計算。
        """

        # 去除重複點並排序
        points = _sorted_unique(self.canvas.points)

        if not points:
            return False

        # 清除上一輪的計算結果
        self.current_diagram = None
        self.steps = []

        # 建立生成器，之後透過 next() 逐步執行
        self.step_iterator = _divide_events(points, self.steps)

        # n 次 SHOW_POINT
        # n-1 次 DIVIDE
        # 3(n-1) 次 Merge 事件
        # 總步驟數為 5n-4
        self.total_events = 5*len(points)-4

        # 初始化執行進度與已完成子圖
        self.event_index = 0
        self.completed_step_diagrams = {}

        # 清除舊畫面，準備顯示新的分治過程
        self.canvas.step_display_points = []
        self.canvas.completed_step_edges = []
        self.canvas.final_edges = []
        self.canvas.clear_overlays()
        self.canvas.result_file_mode = False

        return True


    def reset_step_playback(self):
        """
        停止目前的逐步執行，清除執行進度與暫時畫面。
        保留原始輸入點。
        """

        # 關閉尚未執行完成的生成器
        if self.step_iterator is not None:
            self.step_iterator.close()

        self.step_iterator = None
        self.total_events = 0
        self.event_index = 0
        self.completed_step_diagrams = {}

        # 恢復一般畫布顯示模式
        self.canvas.step_display_points = None
        self.canvas.completed_step_edges = []
        self.canvas.clear_overlays()


    def refresh_completed_step_edges(
        self,
        excluded_diagrams=None
    ):
        """
        重新整理已完成子圖的線段，以黑色顯示。

        正在合併的左右子圖可以暫時排除，
        避免同一條線同時被畫成黑色和藍紅色。
        """

        # 取得需要暫時排除的子圖識別鍵
        excluded_keys = {
            frozenset(diagram.sites)
            for diagram in (excluded_diagrams or [])
        }

        edges = {}

        # 逐一處理已完成的子圖
        for key, diagram in self.completed_step_diagrams.items():

            # 跳過目前正在合併的子圖
            if key in excluded_keys:
                continue

            # 取得可繪製的線段，並利用端點座標避免重複
            for edge in diagram_edges(diagram):
                edges[segment_key(edge.start, edge.end)] = edge

        # 更新畫布上的黑色線段
        self.canvas.completed_step_edges = list(
            edges.values()
        )


    def input_points_changed(self):
        """
        新增輸入點後，清除已失效的計算結果，
        讓下一次 Run 或 Step-by-Step 重新計算。
        """

        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        # 更新目前輸入點的數量
        self.status_label.setText(
            f"Point added. {len(self.canvas.points)} input point(s)."
        )

    def run_algorithm(self):
        """
        Run 按鈕的處理函式。

        使用目前所有輸入點重新執行 Divide-and-Conquer，
        不在中間步驟暫停，直接顯示最終 Voronoi Diagram。
        """

        # 沒有輸入點時，不執行演算法
        if not self.canvas.points:

            QMessageBox.warning(
                self,
                "Warning",
                "No input points."
            )

            return

        # 停止原本的逐步模式，清除舊的計算結果
        self.reset_step_playback()
        self.current_diagram = None
        self.canvas.final_edges = []

        try:
            # 執行完整的分治演算法
            diagram, steps = compute_voronoi(self.canvas.points)

        except Exception as exc:
            # 計算失敗時顯示錯誤訊息
            QMessageBox.critical(self, "Algorithm error", str(exc))
            return

        # 保存最終子圖與每次 Merge 的紀錄
        self.current_diagram = diagram
        self.steps = steps

        # 將 Voronoi 邊轉換成畫布內可顯示的線段
        self.canvas.final_edges = diagram_edges(
            diagram
        )

        # 恢復一般輸入模式
        self.canvas.result_file_mode = False

        self.canvas.update()

        # 顯示輸入點數量與可見的 Voronoi 邊數
        self.status_label.setText(
            f"Run completed. "
            f"{len(self.canvas.points)} input points, "
            f"{len(self.canvas.final_edges)} Voronoi edges."
        )


    def step_algorithm(self):
        """
        每次按下 Step by Step，就執行到下一個 StepEvent。

        根據事件種類更新畫布，呈現分治演算法的中間過程。
        透過生成器保存目前執行位置，不需要每次重新計算。
        """

        if not self.canvas.points:
            QMessageBox.warning(self, "Warning", "No input points.")
            return

        # 第一次按下按鈕時，初始化逐步模式
        if self.event_index == 0 and self.step_iterator is None:
            if not self.prepare_algorithm():
                return

        # 所有步驟已經完成，不再執行
        if self.event_index >= self.total_events:
            self.status_label.setText("All Step-by-Step events completed. Run for a clean final diagram.")
            return

        try:
            # 繼續執行演算法，直到下一個 yield
            event = next(self.step_iterator)

        except Exception as exc:
            QMessageBox.critical(self, "Algorithm error", str(exc))
            self.reset_step_playback()
            self.canvas.update()
            return

        # 更新目前執行步數
        self.event_index += 1
        c = self.canvas

        # 清除上一個事件的暫時畫面，保留已完成的子圖
        c.clear_overlays()
        self.refresh_completed_step_edges()

        # Divide：以藍色與紅色區分左右點集
        if event.kind == "DIVIDE":

            c.left_points = event.left_points
            c.right_points = event.right_points

            # 左右集合的 x 座標能夠分開時，
            # 在兩組點之間畫出垂直分割線
            if c.left_points[-1].x < c.right_points[0].x:
                c.divide_x = (c.left_points[-1].x + c.right_points[0].x)/2

            message = f"Divide | Left = {len(c.left_points)}, Right = {len(c.right_points)}"

        # Base Case：處理單一生成點
        elif event.kind == "SHOW_POINT":

            # 將目前的點加入已處理的點集
            if event.point not in c.step_display_points:
                c.step_display_points.append(event.point)

            # 使用橘色標示當前處理的點
            c.active_point = event.point

            message = f"Base case | ({clean_output_number(event.point.x)}, {clean_output_number(event.point.y)})"

        # 顯示合併前的左右子圖、凸包及 HP
        elif event.kind in ("BEFORE_MERGE", "SHOW_HP"):

            left, right = event.left, event.right

            # 暫時排除這兩張子圖的黑色線段，
            # 改用藍色與紅色顯示
            self.refresh_completed_step_edges([left, right])

            c.left_points, c.right_points = left.sites, right.sites
            c.left_edges, c.right_edges = diagram_edges(left), diagram_edges(right)
            c.left_hull, c.right_hull = left.hull, right.hull

            if event.kind == "SHOW_HP":

                # 將實際計算出的 HP 裁切至畫布範圍
                # 此時左右子圖尚未修剪
                c.hyperplane_edges = [s for e in event.hyperplane if (s := visible_edge(e)) is not None]

                message = "Hyperplane | Green = actual merge HP; child edges are not trimmed yet"

            else:
                message = f"Before Merge | Left = {len(left.sites)}, Right = {len(right.sites)} | dashed = child hulls"

        # After Merge：顯示修剪及合併完成的結果
        elif event.kind == "AFTER_MERGE":

            left, right, merged = event.left, event.right, event.merged

            # 移除已經被合併的左右子圖
            self.completed_step_diagrams.pop(frozenset(left.sites), None)
            self.completed_step_diagrams.pop(frozenset(right.sites), None)

            # 使用合併後的新子圖取代原本的兩張子圖
            self.completed_step_diagrams[frozenset(merged.sites)] = merged

            self.refresh_completed_step_edges()

            # 以紫色虛線顯示合併後的凸包
            c.merged_hull = merged.hull

            message = f"After Merge | {len(merged.sites)} sites | invalid edges removed; purple = merged hull"

        else:
            raise RuntimeError(f"Unknown step: {event.kind}")

        # 最後一個畫面事件完成後，
        # 取得生成器最終回傳的 Diagram，供 Save Output 使用
        if self.event_index == self.total_events:
            self.current_diagram = _finish(self.step_iterator)
            self.step_iterator = None

        # 更新執行進度及畫面
        self.status_label.setText(f"{self.event_index}/{self.total_events} | {message}")
        c.update()

    def load_input(self):
        """
        開啟測資檔案，讀取所有測資，
        並顯示第一組測資的輸入點。
        """

        # 開啟檔案選擇視窗，讓使用者選擇測資檔案
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Voronoi Input",
            "",
            "Input Files (*.in *.txt);;All Files (*)"
        )

        # 使用者取消選擇檔案
        if not path:
            return

        try:

            # 讀取檔案中的所有測資
            datasets = read_test_file(path)

        except Exception as e:

            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

            return

        # 確認檔案內是否有有效的測資
        if not datasets:

            QMessageBox.warning(
                self,
                "Warning",
                "No valid dataset was found."
            )

            return

        # 保存所有測資，並從第一組開始
        self.datasets = datasets
        self.dataset_index = 0

        self.show_dataset(
            self.dataset_index
        )


    def show_dataset(self, index):
        """
        將指定組別的測資顯示在畫布上，
        並清除上一組測資的計算結果與執行狀態。
        """

        # 確認測資索引沒有超出範圍
        if (
            index < 0
            or index >= len(self.datasets)
        ):
            return

        # 清空上一組測資的畫面
        self.canvas.clear_all()

        # 複製指定組別的生成點，避免修改原始測資
        self.canvas.points = list(
            self.datasets[index]
        )

        # 清除上一組測資的演算法紀錄
        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        self.canvas.update()

        # 顯示目前測資的組別、總組數及點數
        self.status_label.setText(
            f"Dataset {index + 1}/{len(self.datasets)}: "
            f"{len(self.canvas.points)} point(s)."
        )

    def next_dataset(self):
        """按照檔案中的順序切換至下一組測資。"""

        # 尚未載入測資時，提醒使用者先載入檔案
        if not self.datasets:

            QMessageBox.information(
                self,
                "Info",
                "Load an input file first."
            )

            return

        # 取得下一組測資的索引
        next_index = self.dataset_index + 1

        # 如果已經到達最後一組，就停止切換
        if next_index >= len(self.datasets):

            QMessageBox.information(
                self,
                "Finished",
                "All datasets have been processed."
            )

            return

        # 更新索引並顯示下一組測資
        self.dataset_index = next_index

        self.show_dataset(
            self.dataset_index
        )


    def save_output(self):
        """將目前計算完成的 Voronoi Diagram 儲存成結果檔。"""

        # 尚未完成演算法時，沒有結果可以輸出
        if self.current_diagram is None:

            QMessageBox.warning(
                self,
                "Warning",
                "Run the algorithm first."
            )

            return

        # 讓使用者選擇儲存位置與檔案名稱
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Result",
            "voronoi_output.txt",
            "Text Files (*.txt)"
        )

        if not path:
            return

        try:

            # 將生成點與 Voronoi 邊以 P/E 格式寫入檔案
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
        """
        載入已經儲存的 Voronoi 結果檔，
        直接顯示其中的點與線段，不重新執行演算法。
        """

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Output",
            "",
            "Text Files (*.txt);;All Files (*)"
        )

        if not path:
            return

        try:

            # 從結果檔還原生成點與線段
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

        # 清除舊畫面，顯示讀取的結果
        self.canvas.clear_all()

        self.canvas.points = points
        self.canvas.final_edges = edges

        # 進入結果檔顯示模式，禁止滑鼠新增點
        self.canvas.result_file_mode = True

        self.canvas.update()

        # 清除舊的演算法紀錄，因為載入的結果只有點與線段，
        # 並未建立包含完整幾何資訊的 Diagram
        self.current_diagram = None
        self.steps = []
        self.reset_step_playback()

        self.status_label.setText(
            f"Loaded output: "
            f"{len(points)} point(s), "
            f"{len(edges)} edge(s)."
        )


    def clear(self):
        """清除所有資料，讓程式恢復初始狀態。"""

        # 清空畫布
        self.canvas.clear_all()

        # 清除已載入的測資與索引
        self.datasets = []
        self.dataset_index = -1

        # 清除演算法結果與逐步執行狀態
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

# ===== END voronoi_fixed.py =====
