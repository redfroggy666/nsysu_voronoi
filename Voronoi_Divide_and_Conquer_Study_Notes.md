# Voronoi Diagram：Divide-and-Conquer 畫圖邏輯整理

## 1. Voronoi Diagram 在做什麼？

給定一組平面上的 generator points，Voronoi Diagram 會把平面切成多個區域。

每個區域內的點，都離某一個 generator 最近。

---

## 2. 兩個點的 Voronoi Diagram

假設只有兩個點：

```text
P1 ●                   ● P2
```

兩點的 Voronoi edge 就是 `P1P2` 的 **垂直平分線（perpendicular bisector）**：

```text
P1 ●         |         ● P2
             |
             |
             |
```

垂直平分線上的任意點 `X` 都滿足：

```text
d(X, P1) = d(X, P2)
```

所以可以記住：

> Voronoi edge = 兩個 generators 的 perpendicular bisector 的「有效部分」。

---

## 3. 為什麼不是畫完整的垂直平分線？

加入第三個點 `P3` 後，某些位置雖然滿足：

```text
d(X, P1) = d(X, P2)
```

但可能：

```text
d(X, P3) < d(X, P1)
```

那麼這個位置就不應該屬於 `P1/P2` 的 Voronoi edge。

真正有效的 Voronoi edge 必須滿足：

```text
d(X, P1) = d(X, P2)
```

而且：

```text
d(X, P1) <= d(X, Pk)
```

對所有其他 generator `Pk` 都成立。

因此 Voronoi edge 通常是：

- line segment
- ray

而不是完整無限直線。

---

## 4. 三個點的 Voronoi Diagram

假設：

```text
P1 ●               ● P2


          ● P3
```

三組 generator pair：

```text
P1 ↔ P2
P1 ↔ P3
P2 ↔ P3
```

每一組都有 perpendicular bisector。

真正有效的部分會交在一個 Voronoi vertex：

```text
P1 ●               ● P2
        \     /
         \   /
          \ /
           X
           |
           |
          ● P3
```

在 Voronoi vertex `X`：

```text
d(X,P1)
=
d(X,P2)
=
d(X,P3)
```

對三角形而言，這個點就是 circumcenter（外心）。

---

# 5. Divide-and-Conquer 的核心想法

先依照 x-coordinate 排序：

```text
P1 P2 P3 P4 P5 P6
```

再切成左右兩部分：

```text
P1 P2 P3 | P4 P5 P6
   SL    |    SR
```

接著：

```text
1. Solve VD(SL)
2. Solve VD(SR)
3. Merge VD(SL) and VD(SR)
```

也就是：

```text
VD(S)
=
Merge(
    VD(SL),
    VD(SR)
)
```

---

# 6. Recursive Base Case

課本的 base case 是：

```text
只有 1 個 point
```

因此兩個點：

```text
P1 P2
```

實際 recursion：

```text
       {P1,P2}
       /     \
    {P1}     {P2}
```

所以 Step-by-Step 顯示：

```text
Step 1 → P1
Step 2 → P2
Step 3 → Merge(P1,P2) → perpendicular bisector
```

---

# 7. 三個點的 Step-by-Step

如果排序後：

```text
P1 P2 P3
```

並切成：

```text
[P1 P2] | [P3]
```

recursion tree：

```text
              P1 P2 P3
              /      \
          P1 P2       P3
          /   \
        P1     P2
```

Step-by-Step：

```text
Step 1 → P1
Step 2 → P2
Step 3 → VD(P1,P2)
Step 4 → P3
Step 5 → Before Merge
Step 6 → After Merge → VD(P1,P2,P3)
```

重要：

> P3 出現時，前面已完成的 VD(P1,P2) 不應該消失。

---

# 8. 四個點的 Step-by-Step

假設：

```text
P1 P2 | P3 P4
```

流程：

```text
Step 1 → P1
Step 2 → P2
Step 3 → VD12

Step 4 → P3
Step 5 → P4
Step 6 → VD34

Step 7 → Before Merge
Step 8 → After Merge → VD1234
```

---

# 9. Merge 真正困難在哪裡？

假設現在已經有：

```text
Left VD                Right VD
```

不能直接把兩張圖疊起來。

因為加入另一側 generators 後：

- Left VD 的某些 edges 會失效
- Right VD 的某些 edges 也會失效

所以需要建立一條：

## Piecewise Linear Hyperplane（HP）

HP 用來分隔：

```text
左側 generators 最近的區域
```

與：

```text
右側 generators 最近的區域
```

---

# 10. 為什麼 HP 不是一條直線？

假設一開始 active generator pair 是：

```text
Left:  P1
Right: P4
```

第一段 HP：

```text
bisector(P1,P4)
```

如果這條 bisector 碰到 Left VD edge，代表 Left side 最近的 generator 改變：

```text
P1 → P2
```

新的 active pair：

```text
(P2,P4)
```

所以下一段變成：

```text
bisector(P2,P4)
```

之後如果碰到 Right VD edge：

```text
P4 → P5
```

下一段：

```text
bisector(P2,P5)
```

所以 HP 是：

```text
bisector(P1,P4)
        ↓
intersection
        ↓
bisector(P2,P4)
        ↓
intersection
        ↓
bisector(P2,P5)
```

因此 HP 是 **piecewise linear**。

---

# 11. Convex Hull 與 Tangent 的用途

Merge 前先計算：

```text
Hull(SL)
Hull(SR)
```

接著找兩個 common tangents：

```text
Upper Tangent
Lower Tangent
```

示意：

```text
Left Hull             Right Hull

   ● ---------------- ●   ← Upper Tangent
  / \                / \
 ●   ●              ●   ●
  \ /                \ /
   ● ---------------- ●   ← Lower Tangent
```

## Upper Tangent

決定 HP 一開始的 active generator pair：

```text
(Px, Py)
```

其中：

```text
Px ∈ SL
Py ∈ SR
```

## Lower Tangent

決定 HP tracing 的終止 generator pair。

---

# 12. Hyperplane Tracing 的完整流程

可以直接背這個：

```text
Left VD + Right VD
        ↓
Find convex hulls
        ↓
Find upper tangent
Find lower tangent
        ↓
Start from upper generator pair
        ↓
Compute perpendicular bisector
        ↓
Find first child-VD edge intersection
        ↓
Change one generator
        ↓
Compute next perpendicular bisector
        ↓
Repeat
        ↓
Reach lower tangent
        ↓
HP completed
```

---

# 13. Generator 如何更新？

目前 active pair：

```text
(Px, Py)
```

其中：

```text
Px = Left generator
Py = Right generator
```

## 如果 HP 撞到 Left VD edge

例如撞到：

```text
Px ↔ Pz
```

Left generator 更新：

```text
Px → Pz
```

新的 pair：

```text
(Pz, Py)
```

## 如果 HP 撞到 Right VD edge

例如撞到：

```text
Py ↔ Pz
```

Right generator 更新：

```text
Py → Pz
```

新的 pair：

```text
(Px, Pz)
```

通常一次 intersection 只會更新一側 generator。

---

# 14. Trim：HP 建好後還沒結束

HP 完成後，需要刪掉失效 edge。

規則：

```text
Left VD:
刪除 HP 右側的部分

Right VD:
刪除 HP 左側的部分
```

最後：

```text
Final VD
=
Valid Left edges
+
HP
+
Valid Right edges
```

可以記成：

```text
Trimmed Left + HP + Trimmed Right
```

---

# 15. Step-by-Step 的顏色代表什麼？

| 顏色 | 意義 |
|---|---|
| 黑色 | 已完成的 recursive VD / Final VD |
| 藍色 | Current Left VD |
| 紅色 | Current Right VD |
| 綠色 | Merge Hyperplane HP |
| 黑點 | Generator Points |

在 `Before Merge` 時：

```text
Blue  = Left VD
Red   = Right VD
Green = HP
```

---

# 16. Canvas Drawing Layers

建議 rendering order：

```text
1. Background
2. completed_step_edges
3. left_edges
4. right_edges
5. hyperplane_edges
6. final_edges
7. points
```

## 為什麼 points 最後畫？

因為如果先畫 point，再畫 edge，edge 可能蓋住 generator point。

所以：

```text
先畫 edge
最後畫 point
```

---

# 17. completed_step_edges 是什麼？

假設：

```text
P1 P2 | P3 P4
```

完成：

```text
P1
P2
VD12
```

此時：

```text
completed_step_edges = VD12
```

接著顯示 P3、P4 時：

```text
VD12 仍然保留
```

完成 VD34：

```text
completed:
VD12
VD34
```

等到 merge 完成：

```text
VD12 + VD34
→
VD1234
```

就應該：

```text
remove VD12
remove VD34
add VD1234
```

所以 completed diagram 的意思是：

> Recursive tree 中已經完成，但還沒有被 parent merge 取代的 subproblem。

---

# 18. Before Merge 與 After Merge

## Before Merge

顯示：

```text
Left VD  = Blue
Right VD = Red
HP       = Green
```

此時不要提前顯示完整 merged result。

## After Merge

清除：

```text
Blue
Red
Green
```

然後顯示：

```text
Merged VD = Black
```

---

# 19. 如何判斷一條 Voronoi edge 是否正確？

如果 edge 是 generators `A`、`B` 的 boundary：

取 edge 上任意點 `X`。

必須：

```text
d(X,A) = d(X,B)
```

而且對所有其他 generator `C`：

```text
d(X,A) <= d(X,C)
```

---

# 20. 如何判斷 Voronoi Vertex？

如果三個 cells 相交於 `V`：

```text
d(V,A)
=
d(V,B)
=
d(V,C)
```

這就是 Voronoi vertex。

---

# 21. 如何 Debug 綠色 HP？

對每一段綠線問：

> 這是哪兩個 generators 的 perpendicular bisector？

例如：

```text
Segment 1: (P1,P4)
Segment 2: (P2,P4)
Segment 3: (P2,P5)
```

合理的 generator sequence：

```text
(P1,P4)
→ (P2,P4)
→ (P2,P5)
```

通常一次只改一側。

---

# 22. 建議測試順序

## Test 1：兩點

```text
(200,300)
(400,300)
```

預期：一條垂直平分線。

## Test 2：三點

```text
(200,200)
(400,200)
(300,400)
```

預期：

```text
三條 Voronoi rays
交於一個 vertex
```

Step：

```text
P1
P2
VD12
P3
Before Merge
After Merge
```

## Test 3：四點 asymmetric

```text
(100,120)
(220,450)
(380,180)
(520,470)
```

先不要用 square 當第一個四點測試，因為 square 是 cocircular degeneracy。

---

# 23. 上台報告版

> First, I sort the generator points by their x-coordinates and divide them into left and right subsets. I recursively construct the Voronoi diagrams of both subsets.
>
> During the merge, I compute the convex hulls and find the upper and lower common tangents. The upper tangent determines the initial generator pair.
>
> I then trace a piecewise-linear hyperplane. Each segment is the perpendicular bisector of one generator from the left subset and one generator from the right subset.
>
> When the hyperplane intersects an edge of either child Voronoi diagram, the corresponding generator changes and a new perpendicular bisector is traced.
>
> The process continues until the lower tangent is reached. Finally, I trim the invalid portions of the left and right diagrams and combine the remaining edges with the hyperplane.

---

# 24. 最重要的 5 句

1. **Voronoi edge = 兩個 generators 的 perpendicular bisector 的有效部分。**
2. **Divide-and-Conquer = Left VD + Right VD + Merge。**
3. **Merge HP 是 piecewise linear，不一定是一條直線。**
4. **HP 撞到 child VD edge → 更新一側 generator → 換新的 bisector。**
5. **Final VD = Trimmed Left + HP + Trimmed Right。**

---

# 25. 一張圖記完整流程

```text
Input Points
    ↓
Sort by x
    ↓
Divide into SL / SR
    ↓
Recursively solve
VD(SL)      VD(SR)
    \        /
     \      /
      Merge
        ↓
Convex Hulls
        ↓
Upper / Lower Tangents
        ↓
Trace Piecewise HP
        ↓
Update Generator Pair
        ↓
Trim Invalid Edges
        ↓
Trimmed Left
    + HP
    + Trimmed Right
        ↓
Final Voronoi Diagram
```
