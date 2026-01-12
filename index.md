# 3DMM / Blendshape / Talking Head 中文 Markdown 教程

本教程面向“从零到可用系统”的学习与实现：覆盖 **3D Morphable Model（3DMM）**、**Blendshape 面部动画系统**、以及 **Talking Head（说话头）生成/驱动** 的经典方法与神经方法。  
文件组织：`index.md` + `chapter1.md` ~ `chapter16.md`（共 16 章）。

---

## 阅读与实践建议

- **想快速跑通一个可控头像 Demo**：建议按顺序阅读 **第 1 → 7 → 9 → 10 → 11 → 12 → 15** 章。
- **更偏研究/论文复现**：重点 **第 8、13、14、16** 章，并回查 **第 2、6、9** 章的基础。
- **更偏动画制作/资产管线**：重点 **第 10、11、15** 章。

---

## 章节目录（16 章）

> 下面是每章的“详细小节清单”。每章对应一个文件：`chapterX.md`。

---

## [Chapter 1：全景概览与路线图](chapter1.md)

- 1.1 本教程覆盖什么：3DMM / Blendshape / Talking Head 的边界与交集  
- 1.2 三类典型系统范式  
  - 参数驱动（3DMM / blendshape weights）  
  - 图像生成（2D warping / GAN / diffusion）  
  - 神经渲染（NeRF / 3DGS / hybrid）  
- 1.3 端到端 Pipeline 总览：输入 → 拟合/驱动 → 渲染/生成 → 输出  
- 1.4 关键术语速查：identity / expression / albedo / SH / viseme / FACS / retarget  
- 1.5 你将实现的最小闭环 Demo（里程碑拆解）  
- 1.6 常见坑预警：坐标系、尺度、光照、时序抖动、口型延迟  
- 1.7 推荐学习顺序（按目标：实时/离线/研究/工程）  
- 1.8 参考资料与开源生态地图（如何在后续章节使用）

---

## [Chapter 2：数学与几何基础](chapter2.md)

- 2.1 向量/矩阵与坐标系：世界/相机/物体坐标  
- 2.2 齐次坐标与变换链：T * R * S 的组合与含义  
- 2.3 旋转表示：Euler / Axis-Angle / Quaternion / SO(3)  
- 2.4 3D 网格基础：顶点、面、法线、UV、拓扑一致性  
- 2.5 最小二乘与 SVD：拟合与降维的核心工具  
- 2.6 PCA 与线性子空间：为什么 3DMM 可行  
- 2.7 数值优化基础：梯度、Gauss-Newton、Levenberg–Marquardt  
- 2.8 概率视角：高斯先验、MAP、正则化的意义  
- 2.9 自动求导与可微图形：把渲染/投影“接进”训练与优化

---

## [Chapter 3：3D 人脸与 3DMM 基础](chapter3.md)

- 3.1 人脸几何与表情运动简介（从“结构”理解参数）  
- 3.2 3D 人脸数据的获取方式：扫描/多视角重建/模板配准  
- 3.3 3DMM 的基本假设：可加性、线性子空间、独立性近似  
- 3.4 代表性模型概览：BFM、FLAME、以及常见衍生  
- 3.5 Correspondence（稠密对应）与模板统一：为什么拓扑很关键  
- 3.6 Identity 与 Expression：身份与表情如何分解  
- 3.7 3DMM 与 Blendshape：两种“表情表示”的关系与差异  
- 3.8 本教程将使用的“参数定义约定”（后续全章统一口径）

---

## [Chapter 4：3DMM 参数化细节](chapter4.md)

- 4.1 形状参数（Identity coefficients）：维度、尺度与约束  
- 4.2 表情参数（Expression coefficients）：PCA 表情 vs blendshape 表情  
- 4.3 纹理/反照率参数：Texture PCA、Albedo 与“颜色”的区别  
- 4.4 细节层：法线贴图/位移贴图/高频细节的表示方式  
- 4.5 光照参数：环境光、方向光、球谐（SH）基础  
- 4.6 材质与 BRDF：Lambert/Phong/微表面（用于理解渲染误差）  
- 4.7 相机参数：内参/外参、弱透视/透视的取舍  
- 4.8 先验与正则：为何需要“看起来像人”的约束  
- 4.9 参数的可解释性：把“系数”变成“可控旋钮”  
- 4.10 数值稳定与单位规范：尺度、归一化、梯度爆炸常见源头

---

## [Chapter 5：人脸检测、关键点与跟踪](chapter5.md)

- 5.1 人脸检测：框选人脸与多脸场景处理  
- 5.2 2D 关键点系统：68/106/468 等标准与差异  
- 5.3 3D 关键点与深度线索：单目 3D landmark 的理解  
- 5.4 时序跟踪：光流、Kalman、One-Euro Filter 的位置  
- 5.5 关键点质量控制：遮挡、漂移、抖动、错误拓扑  
- 5.6 关键点到网格的索引映射：工程落地的关键细节  
- 5.7 人脸区域分割：眼口鼻区域与局部增强  
- 5.8 实时 Pipeline：延迟预算、降采样、异步与缓存策略

---

## [Chapter 6：相机模型与头部姿态估计](chapter6.md)

- 6.1 针孔相机与投影：从 3D 点到 2D 像素  
- 6.2 畸变模型：径向/切向畸变与去畸变  
- 6.3 PnP：用 2D-3D 对应求姿态（EPnP / RANSAC）  
- 6.4 弱透视 vs 透视：何时能用“简化相机”  
- 6.5 姿态平滑与漂移抑制：稳定性工程  
- 6.6 视线与眼球：基本估计思路与常见误差  
- 6.7 相机标定：内参、尺度、坐标系统一  
- 6.8 OpenCV / OpenGL / Unity 坐标系对照表（避免左右/前后颠倒）

---

## [Chapter 7：3DMM 拟合（经典优化路线）](chapter7.md)

- 7.1 拟合问题的形式化：目标函数与未知量  
- 7.2 仅 landmark 的粗拟合：姿态 + 尺度 + 平移  
- 7.3 加入身份/表情：从“对齐”走向“重建”  
- 7.4 加入像素/纹理误差：photometric alignment  
- 7.5 光照估计：SH + albedo 的经典可解结构  
- 7.6 优化器选择：GD / GN / LM 的差异与适用  
- 7.7 多阶段拟合策略：pose → shape → expression → texture  
- 7.8 鲁棒损失与遮挡处理：Huber/Cauchy/Mask  
- 7.9 最小可用实现：从单张图拟合出可渲染参数  
- 7.10 Debug 手册：渲染不对齐、法线反、参数发散、局部最优

---

## [Chapter 8：3DMM 拟合（深度学习路线）](chapter8.md)

- 8.1 直接回归 vs 迭代回归 vs analysis-by-synthesis  
- 8.2 网络结构范式：Backbone + 多头（pose/shape/expr/light）  
- 8.3 监督信号来源：合成数据、伪标签、弱监督  
- 8.4 自监督损失：photometric / perceptual / landmark / identity  
- 8.5 训练技巧：数据增强、domain randomization、正则策略  
- 8.6 把优化“展开”：unrolled optimization 与可微求解器  
- 8.7 视频时序一致：RNN/TCN/Transformer + 平滑约束  
- 8.8 遮挡/表情夸张/多姿态鲁棒性  
- 8.9 评估与可视化：参数分布、误差分解、失败样例分类  
- 8.10 复现注意点：坐标系、渲染器差异、训练数据偏差

---

## [Chapter 9：纹理、光照与可微渲染](chapter9.md)

- 9.1 渲染管线速览：Rasterization 与 Ray-based 思维差异  
- 9.2 可微渲染的核心难点：可见性/离散采样/梯度近似  
- 9.3 常见可微渲染工具形态与对比（能力与坑位）  
- 9.4 UV 与纹理采样：过滤、边界、Mipmap 与伪影  
- 9.5 法线与切线空间：细节贴图如何影响光照  
- 9.6 光照：SH、环境贴图、IBL 的实用做法  
- 9.7 颜色空间：sRGB vs linear、gamma、白平衡对拟合的影响  
- 9.8 阴影/遮挡/自遮挡的处理策略（可微近似）  
- 9.9 皮肤渲染要点：高光、粗糙度、次表面散射（概念到工程）  
- 9.10 实战：用“拟合参数”稳定渲染出可控头像图像

---

## [Chapter 10：Blendshape 系统基础与资产制作](chapter10.md)

- 10.1 Blendshape 的数学：delta shape + 线性混合  
- 10.2 Blendshape vs 骨骼：何时用谁、如何混用  
- 10.3 FACS 与动作单元（AU）：把表情拆成“肌肉动作”  
- 10.4 Viseme：口型形状集与语音学对应  
- 10.5 资产制作流程：雕刻/扫描/修型/拓扑一致/导出  
- 10.6 工具链实践：Blender/Maya/ZBrush/Wrap 的典型职责  
- 10.7 形状冲突与正交化：避免“笑+张嘴”崩坏  
- 10.8 Corrective Shapes：组合修正与驱动条件  
- 10.9 物理与美术约束：眼睑-眼球、牙齿穿插、嘴唇闭合  
- 10.10 运行时格式与命名：FBX/glTF、shape key 规范、版本管理

---

## [Chapter 11：Blendshape 求解与面部驱动](chapter11.md)

- 11.1 从观测到权重：问题定义与可解性  
- 11.2 线性回归求解：landmark → weights 的基础做法  
- 11.3 约束求解：非负、稀疏、范围限制（NNLS/Lasso）  
- 11.4 时序稳定：EMA / Kalman / One-Euro 的对比与调参  
- 11.5 基于 3DMM 的权重映射：让 3DMM 变成 blendshape 控制器  
- 11.6 ARKit blendshape：系数集、命名、常见坑与适配策略  
- 11.7 面捕采集与校准：neutral、范围标定、延迟对齐  
- 11.8 眼动/眨眼驱动：特征提取、阈值、纠错  
- 11.9 在线异常处理：漂移检测、重置、丢帧与补偿  
- 11.10 实战：搭建一个实时 blendshape 驱动链路（输入→权重→渲染）

---

## [Chapter 12：语音驱动口型（Audio-driven Lip Sync）](chapter12.md)

- 12.1 语音到口型的难点：协同发音、同音异形、时延  
- 12.2 表示选择：phoneme / viseme / blendshape 曲线  
- 12.3 音频前端：VAD、mel-spectrogram、MFCC 与工程注意  
- 12.4 强制对齐：对齐的意义、CTC 思路、文本缺失怎么办  
- 12.5 端到端口型预测：RNN/TCN/Transformer 的常见结构  
- 12.6 韵律与情绪：prosody 特征如何影响表情与嘴型  
- 12.7 脸部协同：讲话不仅是嘴（眉、颊、下颌）  
- 12.8 后处理：平滑、峰值保持、提前量（look-ahead）与延迟补偿  
- 12.9 多语言与迁移：跨语言 viseme 映射与发音差异  
- 12.10 实战：从音频生成 ARKit blendshape 动画曲线并驱动头像

---

## [Chapter 13：图像到视频的 Talking Head 方法](chapter13.md)

- 13.1 任务定义：单图/少图驱动、说话头的输入输出  
- 13.2 驱动信号：pose、landmark、3DMM 参数、blendshape 权重  
- 13.3 2D warping 系：光流、关键点变形、局部贴图  
- 13.4 生成模型概览：GAN/扩散模型在 talking head 中的角色  
- 13.5 口腔与牙齿：局部增强、inpainting、可控生成  
- 13.6 身份保持：identity loss、特征一致、反走样  
- 13.7 时序一致性：抖动抑制、跨帧约束、判别器策略  
- 13.8 音画同步：常见指标与训练约束思路（概念+使用）  
- 13.9 失败模式总结：极端姿态、遮挡、表情冲突、光照变化  
- 13.10 实战：用 3DMM/landmark 驱动单图讲话头生成

---

## [Chapter 14：神经渲染头像（NeRF / 3D Gaussian / Hybrid）](chapter14.md)

- 14.1 为什么要神经渲染：真实感、视角一致、细节表达  
- 14.2 NeRF 基础：体渲染、采样、密度与颜色场  
- 14.3 面部 NeRF 的关键：姿态条件、表情条件、canonical space  
- 14.4 动态表示：deformation field、blendshape/3DMM 条件化  
- 14.5 3D Gaussian Splatting（3DGS）概览：优势、代价与适用  
- 14.6 混合方案：mesh + neural detail / 3DMM + neural renderer  
- 14.7 数据与标定：多视角、同步、曝光、光照一致性  
- 14.8 实时化：加速、蒸馏、LOD、分辨率策略  
- 14.9 可编辑性：局部控制、属性解耦、可控渲染  
- 14.10 实战：搭建一个可驱动（pose/expr/audio）的神经头像 Pipeline

---

## [Chapter 15：数据集、评测指标与工程化部署](chapter15.md)

- 15.1 数据类型盘点：3D 扫描、视频、音频-视频、动作捕捉  
- 15.2 数据采集规范：授权、隐私、可追溯与安全存储  
- 15.3 重建/渲染指标：几何误差、PSNR/SSIM/LPIPS 等  
- 15.4 时序指标：抖动、漂移、帧间一致性与延迟  
- 15.5 音画同步评测：同步指标的含义与使用方式  
- 15.6 用户评测：MOS、A/B test、主观真实感拆维度  
- 15.7 工程结构：模块化、配置、可复现训练、日志与可视化  
- 15.8 性能优化：Profiling、批处理、缓存、混合精度  
- 15.9 部署路径：ONNX/TensorRT、移动端、Web、流式推理  
- 15.10 风险与合规：水印、滥用防护、内容策略与免责声明

---

## [Chapter 16：进阶专题与前沿趋势](chapter16.md)

- 16.1 从头到上半身：脖子、肩部、身体协同  
- 16.2 多说话人：共享模型、个性化适配、少样本微调  
- 16.3 风格化与卡通化：toon shader、可控风格迁移  
- 16.4 表情迁移与重定向：不同拓扑/不同表情集的 retarget  
- 16.5 跨域鲁棒：光照变化、压缩伪影、不同相机与肤色  
- 16.6 交互系统集成：ASR→LLM→TTS→驱动→渲染 的接口设计  
- 16.7 防伪与检测概览：深度伪造检测的基本思路与局限  
- 16.8 伦理与法律：肖像权、同意、训练数据、可撤回与审计  
- 16.9 研究前沿：3D foundation models、多模态、可控生成趋势  
- 16.10 结语：继续学习路线（图形/动画/深度学习/系统工程）
