# Chapter 3: 3D 人脸与 3DMM 基础

## 1. 开篇：从“死网格”到“参数化生命”

在计算机图形学中，如果你下载一个静态的 3D 模型（如 `.obj` 文件），它本质上是一个**非结构化**的数据集合——一堆离散的顶点（Vertex）和定义连接关系的面（Face）。对于计算机而言，它不知道哪部分是嘴唇，哪部分是眼皮。如果你想让这个模型“笑”，你必须手动移动数百个顶点，且必须保证移动方式符合解剖学规律。

**3D Morphable Model (3DMM)** 的出现解决了这个问题。它是一种**参数化模型（Parametric Model）**。

它的魔法在于：将高维的、复杂的 3D 人脸几何，压缩进一个极低维的数值空间。在这个空间里，我们不再操作 $x, y, z$ 坐标，而是操作“胖瘦”、“高鼻梁”、“闭眼”这样的**语义参数**。

**本章学习目标**：
1.  **解构数据**：理解稠密对应（Dense Correspondence）是所有算法的物理基础。
2.  **推导核心公式**：深入理解 PCA（主成分分析）在人脸流形中的几何意义。
3.  **模型演进**：对比 BFM（纯线性）与 FLAME（线性+关节）的架构差异。
4.  **辨析概念**：彻底厘清 3DMM 系数与 Blendshape 权重在数学和工程上的本质区别。

---

## 2. 核心论述

### 2.1 物理基础：人脸解剖与数字化

在进入数学之前，先理解我们要模拟的对象。人脸运动并非随意变形，它受限于解剖结构：
1.  **骨骼层 (Skull)**：决定了面部的硬性边界（下颌线、颧骨高低、眼眶深度）。这是 **Identity（身份）** 的基础。
2.  **肌肉层 (Muscles)**：附着在骨骼上，牵引皮肤。如*颧大肌*牵引嘴角向上（笑），*眼轮匝肌*收缩导致闭眼。这是 **Expression（表情）** 的来源。
3.  **皮肤层 (Skin)**：跟随肌肉滑动，并产生皱纹。

**Rule of Thumb (经验法则)**：
> 好的参数化模型必须尊重生物学。例如，下颌骨（Jaw）是绕着耳后关节旋转的刚体，而不是像橡胶一样拉伸。这也是现代模型（如 FLAME）引入“骨骼关节（Joints）”的原因。

### 2.2 数据前置：拓扑一致性与稠密对应

3DMM 能够进行数学运算的前提是：**所有数据必须是对齐的**。

#### 什么是拓扑 (Topology)？
拓扑指的是网格的连接结构。
- 模型 A：1000 个顶点，顶点 #1 在鼻尖。
- 模型 B：5000 个顶点，顶点 #1 在脚后跟。
这两个模型**拓扑不一致**，无法相加减。

#### 什么是稠密对应 (Dense Correspondence)？
为了构建 3DMM，研究人员会扫描成千上万个人的 3D 数据。然后通过**非刚性配准 (Non-rigid Registration)** 算法，将一个标准的**模板网格 (Template Mesh)** 变形包裹到每一个扫描数据上。
结果是：所有扫描数据都被重采样（Resampled）成了具有相同顶点数、相同三角形连接关系的网格。
- **语义锁定**：在所有处理后的模型中，索引为 $i$ 的顶点永远对应人脸的同一个解剖点（如左嘴角）。

```ascii
[原始扫描数据] (杂乱无章)      [注册算法]        [拓扑统一数据] (整齐划一)
Scan 1 (12k verts)  ---->  Deform Template  ---->  Face 1 (5k verts, V_1=Nose)
Scan 2 (80k verts)  ---->  Deform Template  ---->  Face 2 (5k verts, V_1=Nose)
...                                                   ...
Scan N              ---->  Deform Template  ---->  Face N (5k verts, V_1=Nose)
```

只有到了这一步，我们才能把人脸看作数学向量。

### 2.3 3DMM 数学推导：线性子空间

我们将拓扑统一后的人脸网格展开为一个长向量。设模型有 $N$ 个顶点，则形状向量 $S \in \mathbb{R}^{3N}$。

假设我们要表示这成千上万张人脸。如果直接存储，空间巨大。PCA（主成分分析）告诉我们，人脸形状主要分布在一个低维的**线性子空间 (Linear Subspace)** 中。

#### 2.3.1 形状模型 (Shape Model)
任意人脸 $S$ 可以表示为：

$$ S = \bar{S} + \mathbf{U}_{id} \cdot \mathbf{\alpha} $$

*   $\bar{S} \in \mathbb{R}^{3N}$：**平均人脸 (Mean Face)**。通常看起来像一个性别模糊、五官端正的人。
*   $\mathbf{U}_{id} \in \mathbb{R}^{3N \times k}$：**身份基向量矩阵 (Identity Basis)**。这是 PCA 计算出的特征向量（Eigenvectors）。
    *   第 1 主成分（PC1）通常控制人脸的整体大小（大头 vs 小头）。
    *   第 2 主成分（PC2）通常控制胖瘦或性别特征。
*   $\mathbf{\alpha} \in \mathbb{R}^{k}$：**身份系数 (Shape Parameters)**。这是我们要解的未知数。通常 $k$ 取 80~200 即可覆盖 99% 的人脸变化。

#### 2.3.2 纹理模型 (Texture Model)
3DMM 不仅模拟形状，还模拟颜色（Albedo/Texture）。
将每个顶点的 RGB 颜色展开为向量 $T \in \mathbb{R}^{3N}$：

$$ T = \bar{T} + \mathbf{U}_{tex} \cdot \mathbf{\delta} $$

*   注意：现代流程中，为了追求高频细节，往往不再使用基于顶点的颜色（Vertex Color），而是使用高分辨率的 UV 贴图。但在经典的 BFM 拟合中，基于 PCA 的纹理模型仍然是提供颜色先验的重要手段。

#### 2.3.3 表情模型 (Expression Model)
表情是相对于静止形状的偏移量（Offset）。

$$ S_{final} = \underbrace{\bar{S} + \mathbf{U}_{id} \alpha}_{\text{Identity (Static)}} + \underbrace{\mathbf{U}_{exp} \beta}_{\text{Expression (Dynamic)}} $$

*   $\mathbf{U}_{exp}$：**表情基向量**。通常是通过对同一个人做不同表情的扫描数据进行 PCA 得到的 delta shapes。
*   $\beta$：**表情系数**。

### 2.4 模型架构演进：BFM vs. FLAME

这是工程选型中最关键的决策点。

#### 1. BFM (Basel Face Model) - 经典的纯线性模型
- **原理**：完全基于 PCA。$S = \bar{S} + \alpha U_{id} + \beta U_{exp}$。
- **优点**：数学形式简单，求导容易。
- **致命缺陷**：
    1.  **缺乏骨骼概念**：张嘴是通过顶点位移实现的。如果在 BFM 中张大嘴，下巴的网格会被线性拉伸，而不是绕关节旋转，导致下颌线变形失真。
    2.  **无脖子/眼球**：原始 BFM 只有面部蒙皮，没有脖子和眼球的独立控制。
    3.  **纠缠**：有些表情基可能会导致头型轻微变化。

#### 2. FLAME (Faces Learned with Articulated Model and Expressions) - 现代标准
FLAME 结合了 **线性混合蒙皮 (Linear Blend Skinning, LBS)** 和 PCA。它更像是一个游戏里的角色模型。

**公式逻辑**：
$$ M(\beta, \theta, \psi) = LBS( \underbrace{T_P(\beta, \theta, \psi)}_{\text{Pose-dependent Shape}}, \underbrace{J(\beta)}_{\text{Joint Locations}}, \theta, \mathcal{W} ) $$

- **$\beta$ (Shape)**: 控制高矮胖瘦（PCA）。
- **$\psi$ (Expression)**: 控制表情皱纹/微动作（PCA）。
- **$\theta$ (Pose)**: **关键差异点**。包含下颌关节旋转（Jaw rotation）、眼球旋转（Eyeballs）、颈部旋转（Neck）。
- **LBS**: 标准的图形学蒙皮算法，保证网格跟随骨骼运动。
- **Corrective Blendshapes**: 当关节弯曲（如张嘴）时，模型会自动叠加一个修正形状，保持体积感。

**Rule of Thumb**：
- 做**静态单图重建**：BFM 够用。
- 做**视频驱动、Talking Head、Avatar**：必须用 FLAME（或类似 LBS 结构）。因为你需要显式的下颌旋转（Jaw Pose）来驱动口型。

### 2.5 3DMM 系数 vs. Blendshape 权重

这是初学者最容易混淆的概念，二者都是“控制人脸的滑杆”，但数学含义截然不同。

| 特性 | 3DMM Expression Coeffs ($\beta$) | Blendshape Weights ($w$) |
| :--- | :--- | :--- |
| **基向量来源** | PCA 统计计算得出（正交基） | 美术师雕刻或特定扫描（语义基） |
| **语义含义** | **无明确语义**。PC1 可能是“张嘴+抬眉”。 | **明确语义**。如 `jawOpen`, `eyeBlink_L`。 |
| **取值范围** | 无界，通常服从高斯分布（如 -3.0 到 3.0）。 | 有界，通常在 $[0, 1]$ 之间。 |
| **正交性** | 数学上正交（不相关）。 | 语义上独立，但几何上可能有重叠。 |
| **可编辑性** | 极差。无法直接通过调整参数修动作。 | 极好。动画师可以直接拖动滑杆。 |

**工程转换**：
在实际的 Talking Head 系统中，我们通常会在**内部使用 3DMM/FLAME 进行拟合**（因为它的泛化能力强，能覆盖任何人脸），然后**输出时映射到 Blendshape**（因为方便驱动 standard rigs，如 ARKit/Live2D）。

### 2.6 坐标系与参数约定 (Tutorial Convention)

为了避免后续章节的混乱，本教程统一约定：

1.  **坐标系**：**右手系，Y轴向上，Z轴指向屏幕外**（OpenGL 标准）。
    *   *注意*：OpenCV 是 Y 轴向下，Pytorch3D/PyTorch 通常需要显式转换。
2.  **单位**：**米 (meters)**。人脸宽度约为 0.14 - 0.16 米。
3.  **参数符号**：
    *   $\alpha \in \mathbb{R}^{100}$ : Identity (Shape)
    *   $\beta \in \mathbb{R}^{50}$ : Expression
    *   $\delta \in \mathbb{R}^{50}$ : Texture/Albedo
    *   $R \in SO(3), t \in \mathbb{R}^3$ : Camera/Head Pose (Extrinsics)
    *   $f, c_x, c_y$ : Camera Intrinsics

---

## 3. 本章小结

1.  **数据即基础**：3DMM 不是魔法，是建立在拓扑一致的扫描数据上的统计模型。没有稠密对应，就没有 3DMM。
2.  **公式记忆**：$S = \bar{S} + S_{id}(\alpha) + S_{exp}(\beta)$。本质是平均脸加上由于基因决定的形变（Identity）和由于肌肉决定的形变（Expression）。
3.  **BFM vs FLAME**：BFM 是纯线性的数学模型；FLAME 是引入了骨骼关节（Rig）的混合模型，更适合动态驱动。
4.  **正交基 vs 语义基**：3DMM 的参数是统计压缩的结果，不具备直观语义；Blendshape 是人工定义的语义参数。实际系统中常需进行二者转换。

---

## 4. 练习题

### 基础题 (巩固概念)
1.  **数据压缩**：假设一张人脸网格有 10,000 个顶点。每个顶点包含 $(x,y,z)$ 坐标和 $(r,g,b)$ 颜色，使用 float32 存储。
    *   (a) 原始网格需要多少 KB 存储空间？
    *   (b) 如果使用 3DMM，仅传输 $\alpha$ (100维), $\beta$ (50维), $\delta$ (50维), 以及 Pose (6维)，需要多少 KB？计算压缩比。
    *   *Hint: 1 float = 4 bytes.*

2.  **PCA 理解**：如果我们将 3DMM 的 Identity 系数 $\alpha$ 乘以 2.0，生成的人脸会发生什么变化？如果乘以 -1.0 呢？
    *   *Hint: 思考特征向量的线性叠加。乘以负数不仅仅是“变小”，而是走向特征的反面（例如男性特征变女性特征，宽脸变窄脸）。*

3.  **FLAME 结构**：为什么说 FLAME 模型比 BFM 更适合做“张嘴”动作？请从几何变形的角度描述 BFM 张嘴时下巴可能出现的异常。
    *   *Hint: 线性插值 vs 旋转。*

### 挑战题 (工程思维)
4.  **表情解耦的歧义性 (Ambiguity)**：给定一张单目照片，一个人嘴巴微张。算法可能认为：(A) 这个人正在做张嘴表情；(B) 这个人天生下巴骨骼长得就很长，且处于闭嘴状态。
    *   单纯从重投影误差（Reprojection Error）来看，A 和 B 可能产生完全一样的像素。
    *   请提出两种策略来打破这种歧义，让算法偏向于解释 A。
    *   *Hint: 正则化（Regularization）与先验（Priors）。*

5.  **法线计算**：3DMM 生成的是顶点坐标。在渲染时我们需要法线（Normals）来计算光照。
    *   如果直接对生成后的网格计算面法线（Face Normals），是不可导的操作吗？
    *   在深度学习框架中，如何快速计算顶点法线并保持梯度回传？
    *   *Hint: 叉积（Cross Product）是可导的。*

6.  **Blendshape 映射**：假设你有一个 3DMM 生成的网格 $S_{3dmm}$，你想把它近似为一组 ARKit Blendshape 的线性组合 $S_{bs} = S_{neu} + \sum w_i B_i$。
    *   这是一个优化问题：$\min_w || S_{3dmm} - (S_{neu} + \sum w_i B_i) ||^2$。
    *   除了最小化距离误差，为了保证动画不崩坏，你必须对 $w$ 施加什么约束？
    *   *Hint: 表情权重通常不能是负数，且很难超过 1.0。*

<details>
<summary>点击查看参考答案思路</summary>

1.  **答案**：
    *   (a) 原始：$10000 \times (3+3) \times 4 \text{ bytes} = 240,000 \text{ bytes} \approx 234 \text{ KB}$。
    *   (b) 3DMM：$(100+50+50+6) \times 4 \text{ bytes} = 824 \text{ bytes} \approx 0.8 \text{ KB}$。
    *   压缩比：$234 / 0.8 \approx 292$ 倍。极高的压缩率是 3DMM 适合网络传输 Avatar 的原因。

2.  **答案**：
    *   乘以 2.0：人脸特征会被极度夸张（Caricature），变得像讽刺漫画。
    *   乘以 -1.0：人脸会变成“反向脸”。原本胖的变极瘦，原本男性的变极女性化。这通常会生成不真实的人脸。

3.  **答案**：BFM 使用线性加法（$v' = v + \Delta v$）。张嘴时，下巴顶点向下平移。这会导致下颌线变长，或者脸颊像橡胶一样被拉伸，且体积会变小（体积塌陷）。FLAME 使用 LBS，下巴顶点绕关节旋转，保持了骨骼刚性，且脸颊肉会随旋转自然拉伸。

4.  **答案**：
    *   策略 1：**L2 正则化**。$\alpha$ 和 $\beta$ 都服从高斯分布。通常 Identity 的变化范围比 Expression 大。我们可以强加约束，但这不够。
    *   策略 2：**稀疏性约束 (Sparsity)** on $\beta$。假设人大多数时候表情是微弱的，强制 $\beta$ 接近 0。
    *   策略 3 (最有效)：**多帧约束**。如果是一个视频，Identity $\alpha$ 在所有帧必须保持不变，只有 $\beta$ 能变。这样算法就不会把张嘴解释为长下巴了，因为一旦闭嘴，长下巴就解释不通了。

5.  **答案**：叉积是可导的。在 PyTorch 中，通过 `torch.cross(v1-v0, v2-v0)` 计算面法线，然后通过散射（scatter_add）将面法线平均到顶点法线，整个过程完全可微。

6.  **答案**：必须施加 **非负约束 (Non-negativity constraint)**，即 $w_i \ge 0$。还可以施加 **稀疏性约束**（L1 norm），因为一个表情通常只由少数几个 blendshape 组成（例如闭左眼不应该触发嘴角）。通常使用 **NNLS (Non-negative Least Squares)** 求解。
</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 1. 均值漂移 (Mean Shift)
- **现象**：在使用 PCA 模型时，如果你没有加上平均脸 $\bar{S}$，直接用 $\sum \alpha_i U_i$ 重建，你会得到一个看起来像外星人或怪物的破碎网格。
- **原因**：PCA 是围绕均值的波动。基向量描述的是“差异”，而不是“绝对位置”。
- **修复**：永远记住公式里的第一项是 $\bar{S}$。

### 2. 参数尺度爆炸 (The Scale Trap)
- **现象**：在拟合优化时，Loss 很难下降，或者参数 $\alpha$ 震荡。
- **原因**：不同的 3DMM 库对基向量的缩放处理不同。
    - 有些库的 $U_{id}$ 是单位正交基。此时 $\alpha$ 的取值范围通常在特征值 $\sqrt{\lambda}$ 级别（如 $\pm 1000$）。
    - 有些库（如 FLAME/BFM 的某些版本）已经将 $\sqrt{\lambda}$ 乘进了 $U_{id}$。此时 $\alpha$ 是标准正态分布 $N(0,1)$，取值在 $[-3, 3]$ 之间。
- **Rule of Thumb**：拿到模型第一件事，检查 $\alpha$ 的建议范围。如果在优化器里把 Learning Rate 设为 0.01，而参数需要 1000 才能生效，你永远拟合不出来。**建议将参数归一化到标准正态分布空间进行优化**。

### 3. 顶点顺序错乱 (Winding Order)
- **现象**：渲染出来的模型全是黑的，或者开启背面剔除（Back-face culling）后模型消失了，从后脑勺看反而能看到脸。
- **原因**：三角形顶点的定义顺序（顺时针 vs 逆时针）决定了法线方向。不同的 3D 软件和数据集标准不同。
- **修复**：如果发现法线反了，在加载 Face Indices 时交换第二和第三个顶点的顺序（$[v_1, v_2, v_3] \to [v_1, v_3, v_2]$）。

### 4. 刚性对齐的坑 (Rigid Alignment)
- **现象**：拟合时，脸型总是对不准，即使形状参数调得再好。
- **原因**：3DMM 的原点通常在头部中心。而 2D 关键点的中心可能在其他地方。在优化形状之前，必须先解算 **Pose（旋转和平移）**。
- **建议**：拟合流程应该是 `Pose (Rigid) -> Shape (Identity) -> Expression`。不要试图用 Shape 的变形去补偿 Pose 的旋转错误（例如用把脸变歪来模拟头部的旋转），这会产生极度诡异的模型。
