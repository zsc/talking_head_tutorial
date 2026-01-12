# Chapter 10：Blendshape 系统基础与资产制作

## 1. 开篇：从静态模型到动态灵魂

在数字人领域，如果说 **3DMM** 是用统计学方法“算出”一张脸，那么 **Blendshape（混合变形）** 就是赋予这张脸“灵魂”的工业标准。

无论是在好莱坞电影（如《阿凡达》）、3A 游戏（如《最后生还者》），还是在手机上的 Animoji，Blendshape 都是驱动面部微表情的核心技术。相比于骨骼动画（Skeletal Animation），Blendshape 能捕捉皮肤的拉伸、皱纹的堆积以及肌肉的微妙颤动，这些是纯骨骼很难做到的。

本章是美术与技术的交汇点。如果你是算法工程师，你需要知道你的算法输出（系数）最终是如何作用于网格的；如果你是美术或 TA，你需要理解数学限制如何影响你的雕刻方式。

**本章学习目标**：
1.  **透彻理解数学原理**：线性插值（Linear Interpolation）的优势与致命缺陷。
2.  **掌握资产制作管线**：从拓扑布线、扫描处理到 Delta 分离的全流程。
3.  **解剖学与标准**：FACS 系统详解与 ARKit 52 标准工业规范。
4.  **工程落地技巧**：如何处理穿模、体积丢失、法线平滑以及文件体积优化。

---

## 2. Blendshape 的数学本质

### 2.1 核心公式：Delta 叠加

Blendshape 在图形学中的本质是**顶点动画（Vertex Animation）**的一种特殊形式。不同于骨骼蒙皮（计算矩阵变换），Blendshape 仅仅是简单的**向量加法**。

公式回顾：
$$ V_{final} = V_{base} + \sum_{i=1}^{N} w_i \cdot (V_{target\_i} - V_{base}) $$

我们将 $(V_{target\_i} - V_{base})$ 称为 **Delta（差值向量）**。

**ASCII 深度图解：底层数据结构**

在内存中，Blendshape 并不是存储了 N 个完整的头模型，而是存储了 **1 个基础模型 + N 组稀疏的差值向量**。

```text
[ Base Mesh (V0) ]    [ Shape 1: Smile ]      [ Shape 2: Blink ]
   P1 (10, 20, 0)        Delta_P1 (0, 2, 0)      Delta_P1 (0, 0, 0)  <-- 稀疏 (Sparse)
   P2 (11, 20, 0)        Delta_P2 (0, 3, 0)      Delta_P2 (0, -1, 0)
   ...                   ...                     ...
   P99 (鼻子顶点)         Delta_P99 (0, 0, 0)     Delta_P99 (0, 0, 0)

计算 P1 的最终位置 (当 Smile=0.5, Blink=1.0):
Result = (10, 20, 0) + 0.5 * (0, 2, 0) + 1.0 * (0, 0, 0)
       = (10, 21, 0)
```

> **Rule of Thumb (稀疏性原则)**：
> 一个高质量的 Blendshape 数据包中，大部分 Delta 应该是 **(0,0,0)**。
> 例如，“闭眼”的 Shape 不应该包含任何嘴部顶点的位移数据。如果不小心存储了微小的噪声（如 0.0001），不仅浪费内存，还会导致表情叠加时全脸莫名其妙地“浮动”。

### 2.2 线性插值的代价

Blendshape 的数学核心是**线性（Linear）**的。这意味着顶点只能沿直线运动。

*   **优点**：计算极快（GPU 友好），不管叠加多少个表情，计算复杂度都是 $O(1)$（对每个顶点而言）。
*   **缺点**：**旋转运动表现极差**。

**案例：眼睑的运动**
眼球是圆的，眼皮应该沿着眼球表面做**弧线**运动。但 Blendshape 会让顶点走直线（弦），导致半闭眼时，眼皮陷入眼球内部（穿模）。

```text
      正确轨迹 (弧线)         Blendshape 轨迹 (直线)
        /---\                      /---\
       /  |  \                    /  |  \
      |   v   |                  |   |   |
      | EyeBall|                  |   v   |  <-- 穿入内部 (Volume Loss)
       \     /                    \     /
        \---/                      \---/
```

**解决方案**：
1.  **骨骼与 BS 混合**：眼皮主运动用骨骼（旋转），细节褶皱用 Blendshape。
2.  **中间态（In-betweens）**：增加一个 `Blink_50` 的 Shape，强制把中间点拉出来。

---

## 3. 面部解剖学：FACS 与表情基元

不要凭空想象表情。人类面部运动受制于肌肉结构。

### 3.1 FACS (Facial Action Coding System)

FACS 是 1978 年由 Ekman 和 Friesen 建立的系统，它基于**解剖学**定义了面部所有可能的运动单元（Action Units, AU）。

**关键 AUs 解析**：

| AU 编号 | 名称 | 涉及肌肉 | 视觉表现 | 对应 ARKit |
| :--- | :--- | :--- | :--- | :--- |
| **AU 1** | Inner Brow Raiser | 额肌（内侧） | 眉头向上，额头中间出现八字纹 | `browInnerUp` |
| **AU 2** | Outer Brow Raiser | 额肌（外侧） | 眉尾向上，挑眉 | `browOuterUp` |
| **AU 4** | Brow Lowerer | 皱眉肌 | 眉头向中间聚拢并下压（愤怒/思考） | `browDown` |
| **AU 6** | Cheek Raiser | 眼轮匝肌（眶部） | 脸颊上提，眼睛变小（真笑的标志） | `cheekSquint` |
| **AU 12** | Lip Corner Puller | 颧大肌 | 嘴角向斜上方拉伸（微笑） | `mouthSmile` |
| **AU 15** | Lip Corner Depressor | 降口角肌 | 嘴角向下（悲伤） | `mouthFrown` |

> **知识点**：为什么“真笑”和“假笑”不一样？
> 假笑通常只激活 **AU 12**（动嘴）。
> 真笑（Duchenne Smile）会同时激活 **AU 12 + AU 6**（动嘴 + 动眼）。在制作数字人时，如果你的驱动只有嘴动眼不动，就会显得非常诡异。

### 3.2 Viseme (视素) —— 语音的形状

Viseme 是口型动画的基础。虽然音素（Phoneme）有几十个，但视觉上明显的形状只有 10-15 个。

**常用 Viseme 映射表**：

| 口型组 | 包含音素 | 形状特征 | 关键 Shape 组合 |
| :--- | :--- | :--- | :--- |
| **Bilabial (双唇)** | B, P, M | 嘴唇闭合，脸颊微鼓 | `MouthClose` / `JawOpen`=0 |
| **Labio-Dental (唇齿)** | F, V | 上牙咬下唇 | `MouthFunnel` + `JawOpen` (微量) |
| **Interdental (齿间)** | Th | 舌头伸出上下牙之间 | `JawOpen` + `TongueOut` |
| **O-Shape (圆唇)** | O, U | 嘴唇嘟起呈圆形 | `MouthPucker` + `JawOpen` |
| **Wide (扁唇)** | E, I, S, K | 嘴角向两边拉，露齿 | `MouthSmile` (微量) + `MouthStretch` |

---

## 4. 资产制作管线实战

这一节是给 TA 和美术师的实操指南。

### 4.1 步骤一：基础网格（The Neutral Mesh）

一切始于中性脸。
*   **姿态**：双眼平视，嘴唇自然闭合（或微张 1-2mm 以避免粘连），面部无表情。
*   **拓扑（Topology）要求**：
    *   **全四边面（All Quads）**：为了细分和形变平滑。
    *   **布线流（Edge Loops）**：必须围绕眼眶、嘴唇做环状布线。这种布线结构最适合肌肉的同心圆收缩运动。
    *   **开口结构**：眼袋内部、嘴唇内部（口腔袋）必须有足够的几何体，否则张嘴/闭眼时会看到网格破洞。

### 4.2 步骤二：形状生产（Sculpting & Scanning）

这也是目前工业界的两种主流路线：

#### A 路线：手工雕刻 (Hand Sculpting)
*   **工具**：ZBrush, Maya, Blender。
*   **流程**：复制基础头 -> 推拉顶点 -> 导出 Delta。
*   **优点**：完全可控，拓扑绝对干净。
*   **缺点**：极其耗时，真实感依赖美术师水平，难以表现皮肤微观纹理变化。

#### B 路线：扫描 + 传递 (Scan & Wrap) —— *高端主流*
*   **流程**：
    1.  找演员，基于 FACS 表演并进行 3D 扫描（如 50-100 个表情）。
    2.  得到一堆拓扑混乱的高模（Raw Scans）。
    3.  **Wrapping（包裹）**：使用 R3DS Wrap 或类似工具，将标准的“基础网格”像紧身衣一样吸附到每一个扫描高模上。
    4.  **结果**：你得到了一组**拓扑与基础网格完全一致**，但形状是扫描级别的表情模型。
*   **优点**：极度真实，包含真实的毛孔拉伸和不对称细节。

### 4.3 步骤三：分离与清理 (Isolation & Cleanup)

扫描或雕刻的模型往往是不完美的，需要算法介入。

*   **左右拆分**：
    通常演员会同时闭双眼。我们需要通过 Mask（遮罩）将左眼和右眼的 Delta 拆开，生成 `Blink_L` 和 `Blink_R`。
*   **去噪（Thresholding）**：
    对于 `Mouth_Smile`，理论上额头顶点不该动。但扫描数据会有误差。必须强制将额头区域的 Delta 设为 0（Masking）。
*   **正交化（Orthogonalization）**：
    如果在做 `Cheek_Puff`（鼓腮）时，演员不小心闭了一下眼。必须把闭眼的成分从鼓腮的 Shape 中减去，保证 AU 的纯净性。

---

## 5. 进阶：ARKit 52 标准详解

Apple 的 ARKit 定义了一套非常实用的表情集，已成为移动端和即时驱动的事实标准。我们将它们分为几大组：

### 5.1 眼睛与眉毛 (Eyes & Brows)
*   **Blink** (L/R): 闭眼。
*   **Wide** (L/R): 睁大眼（惊恐）。
*   **Squint** (L/R): 眯眼（下眼睑上提，强光或笑）。
*   **Look** (Up/Down/In/Out): *注意：这通常由骨骼驱动眼球，但也需要 Blendshape 配合眼皮跟随眼球转动。*
*   **Brow** (Down/InnerUp/OuterUp): 眉毛的三种基础态。

### 5.2 嘴巴 - 形状 (Mouth Shape)
*   **JawOpen**: 下颌骨旋转打开（张嘴核心）。
*   **MouthClose**: 强制闭嘴（用于 JawOpen 时强行闭唇，做咀嚼动作）。
*   **Funnel**: 漏斗状（吹哨）。
*   **Pucker**: 嘟嘴（亲吻）。

### 5.3 嘴巴 - 运动 (Mouth Motion)
*   **Smile** (L/R): 嘴角上提。
*   **Frown** (L/R): 嘴角下撇。
*   **Dimple** (L/R): 酒窝（嘴角向后拉）。
*   **Stretch** (L/R): 龇牙（嘴角向两边拉，露出牙齿）。
*   **Roll** (Upper/Lower): 抿嘴（嘴唇向内卷）。
*   **Shrug** (Upper/Lower): 撇嘴（嘴唇向上/下提）。

### 5.4 舌头 (Tongue)
*   **TongueOut**: 伸舌头。
*   *(ARKit 的舌头控制相对简单，高精度数字人通常需要额外的舌头骨骼)*

---

## 6. 常见伪影与解决方案 (Gotchas)

### 6.1 组合爆炸与穿模 (Collision)

当多个 Shape 权重都为 1.0 时，线性叠加会产生可怕的怪物。
*   **场景**：Smile (嘴角上提) + Frown (嘴角下垂)。
*   **结果**：数学上抵消了，但几何上可能会导致面颊奇怪的凹陷或纹理拉伸。
*   **解法**：
    1.  **限制逻辑**：在驱动层代码里禁止冲突的 AU 同时出现（如 Smile 和 Frown 互斥）。
    2.  **PSD (Pose Space Deformation)**：制作修正形状。
        *   当 `w_smile > 0.5` AND `w_puff > 0.5` 时，激活 `Corrective_SmilePuff`。
        *   这个修正形状存储的是（完美形状 - 错误叠加形状）的差值。

### 6.2 牙齿漂移 (Floating Teeth)

*   **错误做法**：把牙齿和牙龈做进面部皮肤的 Blendshape 里。
*   **后果**：当 `Cheek_Puff`（鼓腮）时，牙齿变胖了；当 `Smile` 时，牙齿被拉宽了。
*   **正确做法**：
    *   牙齿是**独立网格**。
    *   牙齿只受**头部骨骼**和**下颌骨骼（Jaw Bone）**控制。
    *   绝不要给牙齿做软变形 Blendshape。

### 6.3 黏滞嘴唇 (Sticky Lips)

真实人类说话时，嘴唇张开会有“粘连感”，而不是像机械门一样瞬间打开。
*   **高级技巧**：制作一个 `Lips_Sticky` 的 Shape，当嘴巴刚张开很小角度时激活它，让上下唇内侧保持接触，模拟唾液张力的视觉效果。

---

## 7. 导出与引擎集成

### 7.1 文件格式
*   **FBX**：行业标准。支持 Mesh, Bone, Blendshape, Animation。
*   **glTF**：Web 端首选。体积小，加载快，原生支持 Morph Targets。

### 7.2 命名规范
为了脚本自动化，命名必须统一。
*   **Bad**: `shape1`, `smile_final_v2`, `eyeblink`
*   **Good**: `browInnerUp`, `jawOpen`, `eyeBlinkLeft` (遵循 ARKit 驼峰命名)

### 7.3 法线处理 (Normal Recalculation)
Blendshape 改变了顶点位置，如果法线不更新，光照就是错的。
*   **Unity/Unreal**：在 Import Settings 中，通常需要设置 Normals 为 "Import" 或 "Calculate"。
*   **Shader**：对于高质量皮肤，通常需要在 Vertex Shader 中实时重算切线空间（Tangent Space），或者使用由导数计算法线的特殊材质节点，这会增加 GPU 开销但效果最好。

---

## 8. 本章小结

1.  **Blendshape = Base + Deltas**：它是基于线性叠加的顶点位移。
2.  **拓扑一致性（Topology Consistency）**：这是所有工作的红线，顶点索引不能变。
3.  **FACS 是内功，ARKit 是招式**：理解肌肉运动原理，遵循工业命名标准。
4.  **管线分工**：
    *   **骨骼**：负责下颌旋转、眼球转动（刚性/旋转）。
    *   **Blendshape**：负责皮肤拉伸、表情细节（柔性/线性）。
5.  **修正形状（Correctives）**：解决线性叠加带来的穿模和体积丢失问题。

---

## 9. 练习题

### 基础题 (50%)

1.  **计算题**：
    某顶点的 Base 位置是 $(0, 0, 0)$。
    `Shape_A` 的目标位置是 $(1, 2, 0)$。
    `Shape_B` 的目标位置是 $(-1, 1, 0)$。
    当 $w_A = 0.8, w_B = 0.5$ 时，该顶点的最终坐标是多少？
    *(提示：先算出 Delta，再叠加)*

2.  **概念题**：
    为什么眼球的转动通常不使用 Blendshape 来制作，而是使用骨骼？请从几何运动轨迹的角度解释。

3.  **配对题**：
    将以下语音（Phoneme）与最接近的 ARKit Blendshape 组合进行连线：
    *   /m/ (Mom)  ->  ?
    *   /o/ (Go)   ->  ?
    *   /aa/ (Car) ->  ?
    *   **选项**：`jawOpen`, `mouthPucker`, `mouthClose`, `mouthFunnel`

<details>
<summary>点击查看基础题答案</summary>

1.  **答案**：
    *   Delta A = $(1, 2, 0) - (0, 0, 0) = (1, 2, 0)$
    *   Delta B = $(-1, 1, 0) - (0, 0, 0) = (-1, 1, 0)$
    *   Final = Base + $0.8 \times (1, 2, 0) + 0.5 \times (-1, 1, 0)$
    *   Final = $(0.8, 1.6, 0) + (-0.5, 0.5, 0) = (0.3, 2.1, 0)$

2.  **答案**：
    *   眼球转动是球体表面的**旋转运动（Rotation）**，轨迹是完美的圆弧。
    *   Blendshape 是**线性插值（Linear Interpolation）**，轨迹是直线。
    *   如果用 Blendshape 做眼球转动，中间状态时眼球会变扁、体积缩小，且纹理（虹膜）会产生奇怪的剪切变形。

3.  **答案**：
    *   /m/ -> `mouthClose` (配合微量的 jawOpen，表现双唇紧闭)
    *   /o/ -> `mouthPucker` + `jawOpen`
    *   /aa/ -> `jawOpen` (单纯张大嘴)
</details>

### 挑战题 (50%)

4.  **工程思考题**：
    你正在开发一款手机游戏，角色面部有 200 个 Blendshape。在低端机上运行时，发现 CPU 开销过大。
    请分析：Blendshape 的计算瓶颈在哪里？你可以采取哪些优化策略？（提示：从稀疏性、GPU 计算、LOD 角度思考）

5.  **Debug 实战**：
    美术师交付了一个 `EyeBlink` 的 Shape。你发现当眼睛闭合时，角色的睫毛并没有跟着眼皮下来，而是留在了半空中。
    请列出可能导致这个问题的 3 个原因。

6.  **开放设计题**：
    如果要制作一个“哥斯拉”怪兽的说话头，它的面部结构与人类完全不同（长吻、多排牙齿）。你依然可以使用 FACS 系统吗？如果使用，需要做哪些概念上的迁移或修改？

<details>
<summary>点击查看挑战题提示与答案</summary>

4.  **答案提示**：
    *   **瓶颈**：每帧遍历所有顶点进行 Delta 累加。200 个 Shape x 10000 顶点 = 200万次乘加运算。
    *   **优化 1 (GPU Skinning)**：将计算移至 Vertex Shader / Compute Shader。
    *   **优化 2 (Sparsity)**：大部分 Shape 只影响局部。不应该遍历全脸顶点，只计算受影响的顶点（通过存储稀疏索引）。
    *   **优化 3 (LOD)**：远处时禁用次要表情（如眼角微调），只保留嘴巴开合。
    *   **优化 4 (Baking)**：如果某些组合固定，可以预计算。

5.  **答案提示**：
    1.  **材质分离**：睫毛是独立的 Mesh，美术忘记给睫毛 Mesh 加 Blendshape 了。
    2.  **命名不匹配**：睫毛 Mesh 上有 Blendshape，但名字叫 `Blink`，而脸部叫 `eyeBlinkLeft`，驱动脚本没匹配上。
    3.  **Delta 丢失**：在制作 Delta 时，只编辑了眼皮顶点，忘记框选睫毛顶点一起移动。

6.  **答案提示**：
    *   **可以使用 FACS 核心逻辑**：FACS 基于肌肉功能。怪兽也有“提唇肌”（露出獠牙威慑）、“眼轮匝肌”（保护眼睛）。
    *   **迁移策略**：
        *   `Snarl` (皱鼻/提上唇) 需要被极度夸张，因为这是野兽攻击的前摇。
        *   `JawOpen` 需要改为非线性的骨骼动画，因为怪兽嘴巴张开角度极大（可能超过 90 度）。
        *   新增 `Gill_Breath` (腮部呼吸) 等非人类特有 AUs。
</details>
