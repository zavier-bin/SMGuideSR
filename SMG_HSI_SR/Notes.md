# SMG_HSI_SR 项目说明（2026 版）

> **SMG_HSI_SR = Semantic / Material Guided Hyperspectral Image Super-Resolution**  
> 当前代码主线已经不是早期的“分割引导 SR”，而是：**基于 HyperSIGMA foundation model、参数高效微调、以及 UM（光谱解混）语义引导的高光谱超分辨框架**。

---

## 1. 项目要做什么

本项目面向 **高光谱图像超分辨（HSI-SR）**。

目标不是只把低分辨率高光谱图像放大，而是希望：

- 恢复更清晰的空间细节；
- 保持更真实的光谱曲线；
- 借助 **UM（Unmixing，解混）** 提供的材料语义信息，让 SR 更稳定、更可解释。

一句话概括：

> **用 foundation model 提供强表征，用 UM 分支提取材料/丰度语义，再显式引导 SR 重建。**

---

## 2. 当前方法主线

从 `Update.md` 和当前 `model/` 代码来看，项目已经演化为下面这条清晰主线：

1. **共享 HyperSIGMA backbone** 抽取高光谱空间-光谱特征；
2. 通过 **adapter / LoRA / bridge adapter** 等参数高效模块微调 backbone；
3. 分成两条任务分支：
   - **SR 分支**：输出超分结果；
   - **UM 分支**：输出 abundance（丰度）和重建结果；
4. 使用 UM 输出的 **abundance / endmember** 作为高级语义，去引导 SR；
5. 当前实验上，主研究重点是：
   - `UM -> SR` 单向显式引导；
   - `post-guide` 尤其是 `post-cross`；
   - 两阶段训练；
   - 多 seed 稳定性验证。

---

## 3. 为什么要引入 UM 来做引导

高光谱超分辨与普通 RGB 超分辨不一样：

- 它不仅要恢复纹理，
- 还要维护每个像素的完整光谱特征，
- 而高光谱像素常常对应多种材料混合。

因此仅靠像素级重建损失，容易出现：

- 空间结构恢复了，但光谱失真；
- 或者光谱平滑了，但边缘/类别区域不清楚。

UM 分支提供的正是更“材料层面”的信息：

- **abundance**：这个像素由哪些材料组成、各占多少；
- **endmember**：每种材料的典型光谱原型。

这类信息比离散语义标签更适合 HSI：

- 连续、稠密；
- 覆盖全图；
- 更符合混合像元的物理意义。

所以项目当前的核心思想是：

> **把 UM 视为 SR 的语义来源，而不是一个纯辅助任务。**

---

## 4. 总体结构图

```mermaid
flowchart LR
        A[LR HSI] --> B[HyperSIGMA Backbone]
        B --> C1[SR Neck]
        B --> C2[UM Neck]

        C2 --> D1[UnmixingNet]
        D1 --> E1[Abundance]
        D1 --> E2[UM Reconstruction]
        D1 --> E3[Endmember Matrix]

        E1 --> F[UM Guide]
        E3 --> F

        C1 --> G[SRNet]
        F --> G
        G --> H[SR Output]
```

这张图对应当前代码最核心的执行路径：

- `backbone` 提取共享特征；
- `um_neck + um_stream` 负责解混；
- `sr_neck + sr_stream` 负责超分；
- `abundance / endmember` 通过 pre-guide 或 post-guide 注入 SR 分支。

---

## 5. 代码中的核心模块

### 5.1 入口：`main.py`

训练入口很直接：

```text
加载 YAML 配置
→ 构建 Model
→ 每轮训练 optimize_parameters()
→ 定期 test()
→ update_lr()
```

对应主循环：

```mermaid
flowchart TD
        A[load_config] --> B[Model args]
        B --> C[optimize_parameters]
        C --> D[test]
        D --> E[update_lr]
        E --> C
```

---

### 5.2 总控类：`model/model.py`

`Model` 是整个项目的训练/测试调度中心，负责：

- 初始化目录和实验保存路径；
- 创建 backbone、neck、SRNet、UnmixingNet；
- 初始化 loss 和 optimizer；
- 加载数据；
- 完成训练前向、反向、测试和可视化。

它相当于项目的总装配器。

核心函数职责如下：

| 函数 | 作用 |
| --- | --- |
| `init_network()` | 创建 backbone、`sr_neck`、`um_neck`、`sr_stream`、`um_stream` |
| `init_loss()` | 创建 `HybridLoss` 和 `UnmixingLoss` |
| `init_optimizer()` | 按模块分组设置学习率 |
| `read_data()` | 构建 train/eval/test dataloader |
| `_forward()` | 统一执行 UM + SR 前向 |
| `_backward()` | 计算 SR/UM/一致性等损失 |
| `test()` | 测试指标、保存 best、记录 guide 可视化 |

---

### 5.3 Backbone：`model/backbone/`

项目 backbone 是 **HyperSIGMA**。

它的职责不是直接输出 SR 图像，而是先把 LR-HSI 编码成更强的空间-光谱联合特征。

当前设计思想：

- backbone 提供统一基础表征；
- 主体可冻结，减少训练成本；
- 通过小参数量模块进行微调，而不是整网全量训练。

这也是整个项目“foundation model + PEFT”的基础。

---

### 5.4 Neck：`model/net.py` 中的 `define_Neck()`

neck 使用 `HyperSIGMA` 里的 `Fusion` 模块，把 backbone 输出整理成分支可用的特征。

当前代码中 neck 已经拆为两套：

- `sr_neck`
- `um_neck`

这很重要，说明项目已经从“一个共享 neck”进化到“任务适配器分离”的思路。

原因是：

- SR 和 UM 虽然共享 backbone，
- 但对中间特征的偏好不同，
- 独立 neck 更稳定，也更利于两阶段训练。

---

### 5.5 SR 分支：`model/sr_net.py`

`SRNet` 负责最终的超分重建。

其主结构可以概括为：

```text
融合特征
→ Gate 聚合多层特征
→ UM 引导模块（可选）
→ Upsampler
→ conv_tail
→ 与 bicubic 全局残差相加
→ SR 输出
```

代码里有两个很关键的点：

#### (1) 全局残差学习

`SRNet.forward()` 中先对 LR 输入做 bicubic 上采样：

- `global_upsample(x0)` 作为低频基底；
- 网络只学习 residual；
- 最后 `x + lms` 得到输出。

这让训练更稳定，也更符合 SR 常见做法。

#### (2) UM 引导模块

`AbundanceFeatureGuidance` 是本项目最关键的结构之一。

它支持多种引导方式：

- `FiLM`
- `SPADE`
- `Cross Attention`
- `Spatial Gate`
- `Endmember Attention`
- 可选 `guide gate`

也就是说，SR 分支并不是“简单接收 abundance”，而是支持多种语义注入机制。

---

### 5.6 UM 分支：`model/um_net.py`

`UnmixingNet` 是当前项目区别于传统 SR 框架的另一个核心。

它的功能：

1. 从 UM 特征中预测 abundance；
2. 使用显式端元矩阵 `endmember_matrix` 重建高光谱图像；
3. 为 SR 提供 abundance/endmember 语义。

其前向逻辑很清楚：

```mermaid
flowchart TD
        A[UM feature] --> B[abundance_encoder]
        B --> C[abundance_refine]
        C --> D[softmax sum-to-one]
        D --> E[abundance]
        E --> F[conv with endmember matrix]
        F --> G[UM reconstruction]
```

这里的物理意义也很强：

- abundance 表示材料比例；
- endmember matrix 表示材料光谱原型；
- `recon = E @ A` 对应经典解混思想。

因此这个分支既有学习能力，也保留了解释性。

---

## 6. Guide 机制：项目的关键创新区域

项目目前支持两类 guide 注入：

### 6.1 Pre-guide

在 `sr_neck` 阶段注入引导，即：

- 在 neck/fusion 前后，
- 用 abundance / endmember 调制 backbone 特征。

代码入口：

- `Model._use_pre_um_guide()`
- `Model._forward_neck(... abundance=..., endmember_matrix=...)`

特点：

- 更早介入；
- 更像“特征适配”；
- 对后续融合过程有长期影响。

---

### 6.2 Post-guide

在 `SRNet` 内部进行引导，即：

- 先得到 SR 分支融合特征；
- 再由 `AbundanceFeatureGuidance` 显式调制；
- 然后上采样输出。

代码入口：

- `Model._use_post_um_guide()`
- `SRNet.forward(... abund, endmember_matrix ...)`

根据 `Update.md`，当前最值得继续推进的主线就是：

> **post-guide，尤其是 `post-cross`。**

也就是在 SR 特征层面直接做 cross-attention 式语义注入。

---

### 6.3 当前 guide 经验总结

从更新记录看，项目已经形成比较明确的阶段性认识：

- **主线优先：`UM -> SR` 单向显式引导**；
- `post-cross` 是当前最可信的高收益结构；
- `pre-guide` 更像空间增强器；
- `post + pre` 直接叠加并不稳定；
- 简单标量 gate 目前收益有限；
- `abundance` 是当前最稳定的语义来源；
- `endmember` 有潜力，但更依赖 UM 质量与约束设计。

---

## 7. 训练流程

### 7.1 单次前向流程

当前训练时，一次前向大致如下：

```mermaid
flowchart TD
        A[输入 batch: HR, LR, label] --> B[backbone 提取共享特征]
        B --> C1[UM neck]
        B --> C2[SR neck]
        C1 --> D1[UnmixingNet]
        D1 --> E1[abundance]
        D1 --> E2[um_recon]
        E1 --> F[guide context]
        C2 --> G[SRNet]
        F --> G
        G --> H[sr_output]
        H --> I[SR loss]
        E2 --> J[UM loss]
        I --> K[loss_all]
        J --> K
```

在 `Model._forward()` 里：

- SR 输入通常是 `LR`；
- UM 输入由 `Network.um_input` 控制，默认也是 `lr`；
- 如果开启 guide，就把 `abundance` 和可能的 `endmember_matrix` 传给 SR 分支。

---

### 7.2 两阶段训练思想

虽然训练入口本身是统一的，但从 `Update.md` 来看，项目的实验主线已经收敛到 **两阶段训练**：

#### 阶段一：任务头预训练 / 基础能力建立

- 先让 SR 头学会基础重建；
- 让 UM 头学会基础解混；
- 这时尽量减少复杂 guide 对优化的干扰。

#### 阶段二：微调 + 显式引导

- 加载已有 head；
- 重新适配 neck / adapter / lora 等模块；
- 开启 `UM -> SR` guide；
- 做更精细的结构搜索。

这套思路对应的经验是：

> **先学会各自任务，再学任务之间如何协同。**

---

## 8. Loss 设计

### 8.1 SR 损失：`HybridLoss`

定义在 `model/loss.py`：

- 主体是 `L1Loss`
- 叠加 spatial TV
- 叠加 spectral TV

即：

$$
\mathcal{L}_{sr} = \mathcal{L}_{L1} + \mathcal{L}_{TV-spatial} + \mathcal{L}_{TV-spectral}
$$

含义：

- `L1` 保证像素重建；
- 空间 TV 约束局部平滑；
- 光谱 TV 约束相邻波段变化不要异常震荡。

---

### 8.2 UM 损失：`UnmixingLoss`

UM 的 loss 包括：

- 重建损失 `loss_um_recon`
- 稀疏约束 `loss_um_sparse`
- 端元 TV `loss_um_endmember_tv`
- 可选 HR 辅助项 `loss_um_aux_hr`

形式上可理解为：

$$
\mathcal{L}_{um} = \lambda_r \mathcal{L}_{recon} + \lambda_s \mathcal{L}_{sparse} + \lambda_e \mathcal{L}_{endmember-tv} + \lambda_{aux} \mathcal{L}_{aux}
$$

这体现了 UM 分支不是随便加的辅助头，而是真正带物理约束的材料分解模块。

---

### 8.3 总损失

在 `Model._backward()` 中，整体是任务级组合：

- `loss_sr * sr_loss_weight`
- `loss_um * um_loss_weight`
- 可选 `um_hr` 与 abundance consistency
- 可选 uncertainty weighting

也就是说，本项目并不是简单单 loss，而是：

> **一个多任务、可重加权、可阶段化控制的训练系统。**

---

## 9. 指标与测试

项目测试指标在 `utils/evaluation.py` 中实现，主要包括：

- `PSNR`
- `SSIM`
- `CC`
- `RMSE`
- `SAM`
- `ERGAS`

其中：

- `PSNR / SSIM` 更关注空间重建；
- `SAM` 更关注光谱角度一致性；
- `ERGAS` 是高光谱/遥感里常见综合误差指标。

当前项目已经很明确地不再只看单一 `PSNR`，而是强调：

> **空间质量和光谱质量要一起看，尤其要关注 `PSNR-SAM` 平衡。**

---

## 10. 数据流与数据组织

### 10.1 数据集格式

`utils/data.py` 里 `HSISRData` 读取 `.mat` 数据，并默认从单个文件中读取：

- `hr`
- `lrx{scale}`
- `gt`

返回：

- `gt`：高分辨率 HSI
- `lr`：低分辨率 HSI
- `label`：标签图（目前主线并未作为核心监督使用）

---

### 10.2 数据目录约定

数据由配置指定根目录：

```text
Dataset.data_set_root_path / Dataset.dataset_name / {train, eval, test}
```

例如：

```text
.../Houston/train
.../Houston/eval
.../Houston/test
```

---

## 11. 配置系统

项目配置由 `model/config.py` 定义，使用 dataclass + YAML。

分四块：

- `Training`
- `Testing`
- `Dataset`
- `Network`

这套设计的优点：

- YAML 易做实验管理；
- dataclass 便于 IDE 补全；
- 很多开关直接和研究变量一一对应。

例如当前重要变量包括：

| 配置项 | 作用 |
| --- | --- |
| `enable_sr` | 是否启用 SR 分支 |
| `enable_um` | 是否启用 UM 分支 |
| `use_um_guide` | guide 总开关 |
| `use_pre_um_guide` | pre-guide 开关 |
| `use_post_um_guide` | post-guide 开关 |
| `guide_detach_um` | guide 时是否 detach UM 信息 |
| `detach_um_backbone` | 是否切断 UM 对共享 backbone 的反向影响 |
| `tune_um_in_stage2` | stage2 是否继续训练 UM 头 |
| `n_end` | 端元数量 |
| `f_dim` | neck / head 特征维度 |
| `num_tokens` | backbone token 数 |

---

## 12. 目录结构导读

下面是本项目最值得关注的目录：

| 路径 | 作用 |
| --- | --- |
| `main.py` | 训练主入口 |
| `model/model.py` | 训练/测试总控类 |
| `model/net.py` | 网络组装工厂 |
| `model/sr_net.py` | SR 分支与 guide 注入 |
| `model/um_net.py` | UM 分支与端元矩阵 |
| `model/loss.py` | SR/UM/多任务损失 |
| `model/config.py` | YAML 配置系统 |
| `utils/data.py` | 数据加载 |
| `utils/evaluation.py` | 指标计算 |
| `scripts/` | YAML 生成、调度、后处理脚本 |
| `config/` | 实验配置 |
| `checkpoints/` | 实验输出与模型保存 |
| `Update.md` | 研究迭代记录与经验总结 |

---

## 13. 一个更贴近代码的模块关系图

```mermaid
classDiagram
        class Model {
                +init_network()
                +init_loss()
                +init_optimizer()
                +read_data()
                +optimize_parameters()
                +test()
                +_forward()
                +_backward()
        }

        class HyperSIGMABackbone
        class Fusion
        class SRNet
        class AbundanceFeatureGuidance
        class UnmixingNet
        class HybridLoss
        class UnmixingLoss

        Model --> HyperSIGMABackbone
        Model --> Fusion : sr_neck/um_neck
        Model --> SRNet
        Model --> UnmixingNet
        Model --> HybridLoss
        Model --> UnmixingLoss
        SRNet --> AbundanceFeatureGuidance
```

---

## 14. 项目当前的研究结论（基于 `Update.md`）

截至目前，项目不是在盲目加模块，而是已经形成了一些较稳定的判断：

### 已经比较明确的结论

- 共享 backbone + 双任务头是合理框架；
- UM 不是纯辅助，而是语义来源；
- `UM -> SR` 单向引导比强双向耦合更稳；
- `detach_um_backbone` 对训练稳定性很关键；
- 两阶段训练优于把所有目标一开始混在一起；
- `post-cross` 是当前最值得深挖的 guide 主线；
- 评估必须看多 seed，而不能只看单次最好结果。

### 仍然值得继续探索的方向

- abundance + endmember 联合引导；
- 更细粒度的 guide gate；
- pre-guide 作为弱残差辅助；
- 端元质量约束与置信度机制；
- 更好的空间-光谱平衡策略。

---

## 15. 本项目适合怎样写论文/汇报

如果把当前代码与更新记录整理成论文叙事，比较自然的逻辑是：

### 题目层面

- Foundation model for HSI SR
- Parameter-efficient tuning
- UM-guided super-resolution
- Interpretable material-aware reconstruction

### 方法主线

1. HyperSIGMA 提供统一高光谱表征；
2. 双分支结构实现 SR 与 UM 协同；
3. abundance/endmember 作为高层材料语义；
4. 通过 pre/post guide 注入 SR；
5. 两阶段训练提升稳定性。

### 实验主线

1. 无 guide baseline；
2. pre-guide vs post-guide；
3. abundance-only vs abundance+endmember；
4. detach / stage2 / neck reset；
5. 多 seed 稳定性。

---

## 16. 最后一句话总结

这个项目现在的本质，不再是旧版文档里描述的“分割引导高光谱超分辨”，而是：

> **一个以 HyperSIGMA 为共享 backbone、以参数高效微调为训练策略、以 UM 材料语义为核心引导信息、面向空间-光谱共同优化的高光谱超分辨研究框架。**

如果只记住一张图，可以记住下面这张：

```mermaid
flowchart LR
        A[LR-HSI] --> B[HyperSIGMA]
        B --> C[UM Branch]
        B --> D[SR Branch]
        C --> E[Abundance / Endmember]
        E --> D
        D --> F[HR-HSI]
```

它就是本项目当前最核心的结构表达。
