# 视频看到一百万 token，显存还必须跟着涨吗？CausalViT 把时序记忆和 token 压缩拆成了两件事

给长视频模型加帧，最容易撞上的不是“看不懂”，而是“塞不下”：逐帧 ViT 把每帧当成互不相干的照片，时序理解全丢给后面的 LLM；全局时空注意力倒是能让帧与帧交流，却连未来帧也一起看，计算量还随时长平方增长。直播流和多轮智能体更尴尬——历史 KV 越攒越长，新问题一来，视觉 token 又得重新预填充。

CausalViT 的选择挺干脆：**帧内允许双向看，帧间只许回头看；远程历史压进固定状态，近处细节留给小窗口；进入 LLM 之前，再按视觉信息删掉冗余 token。** 它不是给已有 ViT 外挂一个视频适配器，而是从图像预训练开始，就把语言模型里的混合线性注意力骨架改造成视觉编码器。

> **核心摘要**：CausalViT 用 24 层的 3:1 混合架构组合 Kimi Delta Attention（KDA）与 Mixture-of-Time Attention（MoTA），在固定分辨率下让视频计算随帧数线性增长，并把历史显存限制在固定递归状态与最近 8 帧缓存内。配套的 PatchSelector 不看问题，仅凭上下文化视觉特征筛选 token，再用 D2S-OPD 让稀疏输入下的学生 LLM 对齐全量输入教师。实验中，图像理解均分比最强对比编码器高 3.40 点，冻结编码器的视频均分达到 43.50；大模型在 256K 上下文、保留 40% 视觉 token 时获得 2.23 倍 prefill 加速。我的判断是，它最值钱的不是某个单点算子，而是把“视频编码的历史成本”和“LLM 读取视觉的成本”分开治理；不过，数据规模、算子实现与端到端延迟的披露还不够完整，百万 token 的标题不能直接被读成整套系统恒定显存。

---

## 📖 论文信息

- **标题**：CausalViT: A Native Causal Vision Encoder at Million-Token Scale
- **arXiv**：2612.11463，v2
- **时间**：2026 年 12 月 7 日提交，12 月 9 日更新 v2
- **机构**：KlingAI Research（论文页署名）
- **作者**：Muxi Diao, Lele Yang, Jiankang Chen, Bin Wen, Jiapeng Chen, Xiaohui Chen, Yulong Chen, Yuzhe Chen, Anran Ding, Haonan Fan, Yiyang Fan, Hongyi Fu, Xujie Han, Yufei Han, Wentao Hong, Kaiyu Jiang, Shixin Jiang, Bingyi Li, Chunyang Li, Xiaowei Li, Yingxin Li, Zihan Lin, Changyi Liu, Mingqiao Liu, Xikai Liu, Xinwei Long, Yancheng Long, Zeyi Lu, Na Nie, Yijie Nie, Qile Su, Jianxiong Wang, Xu Wang, Yunkun Wang, Zeyu Wang, Qingliu Wu, Yu Xia, Hanwei Xiao, Haoyang Xu, Wenbin Xu, Zhonghao Yan, Haoyu Zhang, Luoyuan Zhang, Qi Zhang, Tianke Zhang, Xuanyu Zheng, Lingzhi Zhou, Tingting Gao, Chengru Song
- **论文**：[arXiv 摘要页](https://arxiv.org/abs/2612.11463)
- **项目页**：[causalvit.github.io](https://causalvit.github.io/)

---

## 🎯 痛点不是视频太长，而是两个成本被混在了一起

假设一段视频有 $T$ 帧，每帧切出 $P$ 个 patch。逐帧 ViT 每层大致支付 $TP^2$，历史不缓存，很省；可同一物体在第 1 帧和第 100 帧出现，编码器并不知道它们有什么关系。LLM 收到的仍是一长串孤立视觉快照，运动和事件边界只能靠下游硬学。

全局时空 ViT 把序列拉平成 $TP$ 个 token 做注意力，交互当然更充分，代价也直接变成约 $T^2P^2$。它还不满足流式因果：要算第 $t$ 帧，就把未来帧也放进感受野，离线视频尚可，实时输入没法这么干。

CausalViT 把问题拆成两条账：

| 环节 | 传统做法的麻烦 | CausalViT 的处理 |
|---|---|---|
| 视觉编码器读取历史 | 逐帧无时序；全局注意力历史持续增长 | KDA 固定状态记远程历史，MoTA 缓存最近 8 帧局部细节 |
| LLM 读取视觉特征 | 编码器再省，全量 token 仍会挤爆 prefill | PatchSelector 先筛到 10%、25% 或 40%，D2S-OPD 再适配解码器 |
| 多轮、多解码器复用 | 按问题或注意力选 token，换问题常要重选 | 选择器完全不看 query，选完可缓存并跨 LLM 复用 |

这个划分是我觉得最实用的地方。很多工作只压 LLM 输入，却不处理视觉编码本身；另一些只优化编码器，又把海量输出原样塞给语言模型。这里两笔账终于分开了。

但有个边界必须说清：**恒定的是历史记忆，不是整次前向的全部显存。** 当前帧激活、帧内注意力和训练中间量依然存在；固定分辨率下，计算随帧数线性增长，也绝不是零成本。

---

## 🏗️ 24 层骨架：三层压缩记忆，一层精确回看

CausalViT 的 24 个 block 分成 6 组，每组都是 3 个线性注意力 block 加 1 个帧注意力 block。Stage 1 中它们分别是 Gated DeltaNet（GDN）和帧内 Attention；Stage 2 再把前者转为 KDA，把后者扩成 MoTA。

这套 3:1 配比并非凭空出现。KDA 的前身来自 Kimi Linear，GDN 也已被 Qwen3-Next 等混合架构采用：线性递归层负责便宜地搬长程信息，少量全注意力层补回精确检索能力。CausalViT 的增量在于把这套语言模型经验改成“帧内双向、帧间因果”的视觉规则，并设计专门的近邻时间注意力。

### KDA：让每个特征通道拥有自己的遗忘速度

GDN 的一个 head 只有一个标量遗忘门，所有 key 通道以相同速度衰减。视频里这太粗了：场景布局可能几十秒不变，手部动作和局部光照却几帧就变。KDA 将标量门换成通道级向量，状态尺寸仍是每个 head 的 $O(d_kd_v)$，但不同通道可以保留不同时间尺度的信息。

转换方式也很巧。Stage 2 给每个通道增加零初始化的 decay residual，偏置沿用 GDN 参数，因此训练第 0 步时，KDA 与原 GDN 的函数完全一致。不是“加载图像权重后让视频训练自己收拾残局”，而是先保证不扰动已经学好的图像表征，再逐渐分化各通道的记忆长度。

说实话，这种 function-preserving conversion 比单纯堆一个新模块更打动我。它让超大规模 Stage 2 不必从噪声里重新学视觉语义。

### MoTA：当前帧全局看，历史帧只看对齐的 3×3 邻域

KDA 擅长压缩，却不可能在固定状态里无损保存所有局部细节。MoTA 负责补这一刀：对第 $t$ 帧位置 $p$ 的 query，候选集合写成

$$
\mathcal{C}_{t,p}=\{(t,u):u\in\mathcal{P}_t\}\cup
\bigcup_{\ell=1}^{\min(W,t)}\{(t-\ell,u):u\in\mathcal{N}_k(p)\}.
$$

其中 $\mathcal{P}_t$ 是当前帧所有 patch，$\mathcal{N}_k(p)$ 是历史帧中以对应位置为中心的 $k\times k$ 邻域。论文取 $W=8$、$k=3$，所以每个 query 最多增加 $8\times3\times3=72$ 个历史候选。

历史分支还带一个由 query 条件化的时间门控，按回看距离和空间偏移调制 logit。当前帧与历史分支共享一次联合 softmax，不是各自归一化后随便加权。工程实现则把两路拆开：当前帧用成熟的 FlashAttention，历史稀疏分支用 TileLang kernel，再通过 log-sum-exp 精确合并。

在固定 $P$ 下，一层 MoTA 的注意力上界为

$$
A(T,P)\le TP(P+Wk^2),
$$

所以帧数方向是线性的，历史 KV cache 为 $O(WPd)$。注意，$TP^2$ 仍在：高分辨率单帧本身不便宜，被消掉的是跨全部历史的平方项。

### 连续时间编码：第几帧和过了几秒，不是一回事

变帧率输入里，帧号只能描述顺序。相邻两帧可能相隔 40 毫秒，也可能相隔 2 秒，若编码相同，模型很难区分快速运动和长时间停顿。

CausalViT 同时编码帧序号、相对起始时间和相邻采样间隔，使用 Fourier 特征与归一化对数特征，再经线性层加到该帧全部 patch 上。没有时间戳时，时间通道置零而保留帧序；静态图则自然退化为单帧、空历史输入。这个设计不花哨，但对直播流和抽帧策略变化很重要。

---

## 🔧 两阶段训练：先学“看懂图”，再学“记住发生过什么”

![CausalViT 两阶段预训练与下游适配流程](https://arxiv.org/html/2612.11463v2/fig1_overview.png)

*图 2：左侧 Stage 1 用 200 亿图文对，以 SigLIP 与 SuperClass 联合监督训练 GDN + 帧内注意力；中间 Stage 2 转成 KDA + MoTA，在 50 亿图像和 100 万小时视频上接大规模 LLM 做多模态语言建模；右侧冻结编码器，只适配 projector 与下游 LM，PatchSelector 是可选的压缩通路。图中也清楚标出了训练与冻结边界。*

Stage 1 从 Qwen3.5-0.8B-LM 初始化 24 层视觉骨干，而不是随机初始化。输入保持长宽比，以 14×14 patch 切分；这一阶段的单图面积对应 16 至 1,024 个 patch。监督由 SigLIP 与 SuperClass 等权相加：前者做全局图文对齐，后者预测去重后的 caption 词表，并用平滑在线 IDF 压低常见词权重，强化文字与判别性概念。

训练分成两个连续子阶段：约 120 亿 seen pairs 时峰值学习率为 $5\times10^{-4}$，随后约 90 亿 seen pairs 用 $1\times10^{-4}$。全局 batch size 为 32K，优化器采用带 Moonlight update-RMS scaling 的 Muon，SigLIP logit scale 上限取 30。

Stage 2 加入 50 亿图像与 100 万小时视频，文本监督包含 caption 和 QA。训练先冻结 Stage 1 骨干及大规模 LLM，只学新增时间模块与 projector；随后解冻编码器、projector 和 LLM 端到端联合训练。完成后把 LLM 拆走，导出的 CausalViT 可以冻结并迁移到别的解码器。

这里我看到一个很明确的工程路线：**图像语义、因果时序、具体下游解码器分层训练**。代价是流程很重，收益是同一视觉资产能反复复用，而不是每个 MLLM 都重新炼一只眼睛。

---

## ✂️ PatchSelector：不看问题，反而更方便多轮复用

CausalViT 输出已经带时序上下文，相邻帧特征因此高度重复。论文在 64 个 SSV2 诊断视频上发现，57.6% 的空间合并 token 能在前一帧对应 3×3 邻域中找到余弦相似度超过 0.95 的匹配。既然重复这么多，就别把它们全交给 LLM。

PatchSelector 给每个 token 三类线索：当前上下文化特征、与上一帧同位置特征的时间差、与八个空间邻居的局部对比。共享 MLP 融合这些信息，再接 10%、25%、40% 三个预算头。推理时按连续时间 chunk 分配配额，各 chunk 内做确定性 Top-K，避免某个高动态片段吃光整段预算。

![PatchSelector 与 D2S-OPD 的训练和推理流程](https://arxiv.org/html/2612.11463v2/patchselector_pipeline.png)

*图 4：上半部分是只看视觉线索的推理路径，在 10%、25%、40% 三种预算下做 chunked Top-K，并按原序列顺序 gather；左下用冻结 projector + LM 的 caption likelihood 和预算奖励，通过 GRPO 只更新 selector；右下的 D2S-OPD 中，教师看全量 $Z_F$，学生看稀疏 $Z_M$，二者读取同一条学生 rollout，只更新学生 LM。*

训练选择器时，caption 只用于计算奖励，不作为选择器输入。奖励比较稀疏、全量、空视觉三种输入下的 caption loss，并对“去掉视觉后损失明显升高”的词提高权重，减少模型靠语言惯性预测通用词就拿到高分的情况。每个视频、每个预算采样一组 Bernoulli mask，再用组内相对优势做 GRPO 风格更新；编码器、projector 和 captioning LLM 全冻结。

只选 token 还不够。一个习惯全量视觉前缀的 LLM，突然看到稀疏序列，分布已经变了。D2S-OPD 因而让教师与学生从同一 checkpoint 出发：学生基于稀疏 token 自由生成，教师看全量 token，但评估学生刚生成的同一前缀；在回答位置最小化全词表反向 KL：

$$
D_j=D_{\mathrm{KL}}(p_{\mathrm{S},j}\|p_{\mathrm{T},j}),\qquad
p_{\mathrm{S},j}=P_\phi(\cdot\mid x,Z_M,\hat y_{<j}),\quad
p_{\mathrm{T},j}=P_{\bar\phi}(\cdot\mid x,Z_F,\hat y_{<j}).
$$

这一步更新的是学生语言模型主干，CausalViT、projector、PatchSelector 以及 token embedding/output 权重保持冻结。它蒸馏的不是教师自己生成的标准答案，而是**教师如何评价学生实际走到的轨迹**。这正是 on-policy 的关键。

---

## 📊 实验：图像没丢，长视频有涨，压缩点却不能只看最好的一行

### 图像检索与理解

零样本 Recall@1 如下，XM3600 对英文和中文取平均：

| 编码器 | Flickr30K T→I / I→T | COCO T→I / I→T | XM3600 T→I / I→T |
|---|---:|---:|---:|
| SigLIP | 83.04 / 94.30 | 54.31 / 72.38 | 30.74 / 39.08 |
| SigLIP 2 | 83.40 / 94.50 | 56.19 / 72.04 | 54.51 / 64.33 |
| CausalViT | **85.74 / 95.70** | **59.56 / 78.04** | **68.52 / 76.24** |

六列全胜。尤其 XM3600，相对 SigLIP 2 分别高 14.01 和 11.91 点。不过这里不是同数据、同训练量的纯架构对照，检索结果同时吸收了 200 亿多语图文训练的红利，不能把差距全记在 KDA/MoTA 头上。

接到冻结的 Qwen3-0.6B 下游设置中，各编码器共享相同的 0.5B token connector alignment 和 2B token 多模态调优数据：

| 编码器 | OCRBench | RealWorldQA | MMStar | AI2D | TextVQA | SimpleVQA | 平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KeyeViT-2.0 | 41.10 | 44.84 | 36.67 | 30.93 | 44.72 | 22.16 | 36.74 |
| SigLIP 2 | 45.70 | 45.88 | 33.40 | 29.34 | 48.00 | 23.96 | 37.71 |
| MoonViT-V2 | 52.40 | 48.37 | 38.73 | 33.13 | 45.70 | 22.58 | 40.15 |
| CausalViT | **56.80** | **50.33** | 38.00 | 30.44 | **58.62** | **27.10** | **43.55** |

均分比 MoonViT-V2 高 3.40 点，但只赢六项中的四项，MMStar 和 AI2D 没赢。真正拉开差距的是 TextVQA 与 OCRBench，比较符合 SuperClass 对文字语义的定向强化。看到“全面领先”时，还是该回表格数一数。

### 冻结编码器的视频迁移

所有非原生配置都用冻结视觉编码器，在相同数据上训练新的 projector 和 Qwen3.5-0.8B-LM；评测使用全量视觉输入和 non-thinking decoding。

| 配置 | Video-MME | MMVU | LVBench | 平均 |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B 原生多模态 | 48.33 | 36.00 | 38.99 | 41.11 |
| SigLIP 2 | 47.33 | 32.60 | 36.80 | 38.91 |
| MoonViT-V2 | 47.93 | 32.70 | 37.96 | 39.53 |
| CausalViT Stage 1，逐帧 | 51.48 | 34.70 | 40.93 | 42.37 |
| CausalViT Stage 2，因果视频 | **51.93** | 35.91 | **42.67** | **43.50** |

Stage 2 比最强外部基线 MoonViT-V2 高 3.97 点，比自身逐帧 Stage 1 高 1.13 点。后者更接近时序模块的净收益，前者还混有视觉预训练差异。最大增幅落在 LVBench，符合长程记忆的设计目标；MMVU 上原生 Qwen 仍有 36.00，略高于 CausalViT 的 35.91，也不是每列都赢。

### 稀疏化：25% 在 0.8B 上最稳，40% 经蒸馏后更适合 4B

| Qwen3.5-0.8B-LM 保留率 | Video-MME | MMVU | LVBench | 平均 | 相对全量 |
|---|---:|---:|---:|---:|---:|
| 100% | 51.93 | 35.91 | 42.67 | 43.50 | — |
| 10% | 48.96 | 35.30 | 42.09 | 42.12 | 降 1.39 点 |
| 25% | 50.07 | 36.00 | 43.31 | 43.13 | 降 0.38 点 |
| 40% | 50.14 | 34.70 | 42.67 | 42.50 | 降 1.00 点 |

有点反直觉：保留 40% 反而不如 25%。原因不是多留 token 有害，而是三个预算头各自学习排序，并不存在嵌套保证，不同预算并非严格单调。这也提醒我，部署时不能默认预算越大越好，得逐点验证。

换到 Qwen3.5-4B-LM，0.8B 上训出的 selector 可直接复用，但未适配时 40% 保留率均分只有 55.34，相比全量 57.36 降 2.01 点。D2S-OPD 后，同一保留率达到 57.63；对应学生自己的全量参考为 57.85，差距缩到 0.22 点。蒸馏后的全量输入也涨到 57.85，所以这部分收益不全是“稀疏适应”，训练过程本身也改善了学生。

| 4B 学生状态 | 25% 保留均分 | 40% 保留均分 | 对应全量均分 |
|---|---:|---:|---:|
| D2S-OPD 前 | 55.20 | 55.34 | 57.36 |
| D2S-OPD 后 | 56.48 | 57.63 | 57.85 |

最能支撑跨解码器复用的是大模型结果：同一个 selector 不再训练、解码器也不做 D2S-OPD，40% 保留在五个视频基准上的均分从 77.53 到 77.92，四项上升、LVBench 降 1.03 点；256K 设置下 LLM prefill 加速 2.23 倍。这个加速只针对语言模型 prefill，**不包含 CausalViT 全量编码成本**。把 2.23 倍写成整个多模态系统提速，就越过了论文证据。

---

## 🔬 消融：真正该看的，是“因果”到底贡献了多少

受控实验让逐帧与因果编码器从同一 Stage 1 checkpoint 出发，用同一个大规模 LLM 和相同多模态 LM 目标训练：

| 指标 | 逐帧 | 因果视频 | 差值 |
|---|---:|---:|---:|
| 三个视频基准平均 | 38.14 | 39.25 | 高 1.11 点 |
| Video-MME | 45.78 | 45.28 | 低 0.50 点 |
| Video-MMMU | 43.33 | 44.89 | 高 1.56 点 |
| LVBench | 25.31 | 27.57 | 高 2.26 点 |
| 三个图像基准平均 | 58.86 | 59.61 | 高 0.75 点 |

这组结果比跨模型主表更有说服力：因果时序的收益集中在 Video-MMMU 和 LVBench，Video-MME 略降；图像没有整体退化，但 MathVista 也小降 0.28 点。收益存在，幅度却没有“百万 token”这个标题那么张扬。

MoTA 窗口分析也挺扎实。诊断模型使用 8 帧历史配 7×7 邻域时，3×3 区域只占 18.4% 空间位置，却拿到 32.1% 历史注意力。另一组把历史扩到 32 帧，最近 8 帧只含 25% 时间位置，却获得 32.5% 历史注意力。把窗口从 32 缩到 8，历史候选上限从 288 降到 72，有直接测量支撑，不是拍脑袋选参数。

Stage 1 还有两个很“训练工程”的发现。6k 步时，语言模型初始化在 Flickr30K T→I 上为 10.10，随机初始化仅 5.00；15k 步、相同峰值学习率下，Muon 在该项达到 50.86，AdamW 为 28.72。只是这些都是早期训练对照，不能直接外推为最终同等算力收益。

---

## ⚙️ 百万 token 能跑，靠的不只是复杂度公式

论文给了单层 KDA 与 DeepSeek Sparse Attention（DSA）的 8K 到 4M token 对照，BF16、batch size 1。4M 时 KDA 前向为 1.67 秒，DSA 为 94.6 秒，比值 56.6 倍；含输入输出激活的峰值显存为 16.6 GiB 对 76.1 GiB。

这数字很抓眼，但我会克制一点：它比较的是特定实现下的单层前向，测试 DSA 在选择前仍会对所有 key 打分，不是完整 24 层编码器，也不是端到端 MLLM。它能支持“递归状态有扩展性”，不能单独证明“整套系统快 56.6 倍”。

真正难的是 kernel 和分布式执行。MoTA 训练 kernel 对一个 4×8 query tile 共享 6×10 历史 halo，把 288 个展开邻域条目变成 60 个唯一位置，K/V 加载减少 4.8 倍；当前帧与历史分支通过 LSE 精确合并，反向不物化完整注意力矩阵。KDA 则用时间分段、状态合成和高精度 transition summary 做序列并行，并处理无界 softplus decay 带来的溢出问题。

混合图片、视频 batch 还要让 KDA chunk 与完整帧边界对齐，MoTA 只交换边界所需的有限历史 K/V。加上视觉数据并行负载均衡和分阶段 backward，论文报告 256K 上下文时视觉反向峰值省约 10GB。我的感受是，这部分不像附录式工程注脚，反而是方案能否成立的半边天。

---

## 💡 我的判断：值得细读的是系统分工，不是一个“恒定显存”标签

CausalViT 的贡献可以压成三层。

**架构层**，KDA 固定递归状态与 MoTA 最近邻直读形成互补，避免把远程压缩和局部细节强塞进同一种注意力。**训练层**，GDN 到 KDA 的等函数转换、图像到视频的两阶段扩展，让已有图像语义尽量不被破坏。**系统层**，PatchSelector 把编码器输出与 LLM prefill 解耦，D2S-OPD 再修复稀疏前缀带来的解码器分布偏移。这三层拼起来，才是完整方案。

局限也很实在。论文没有给出充分的端到端墙钟拆解，视觉编码、selector、projector、LLM prefill 各自占比多少还不清楚；Stage 2 的两阶段训练步数、完整算力与硬件配置披露有限，大模型也只以 large-scale LLM 表示。静态图超高分辨率可到 81,920 patch，帧内 $P^2$ 项依旧存在。query-independent 选择便于复用，却无法针对“找一次短暂出现的小物体”之类问题按需保留证据，10% 预算的性能下降已经暴露了这种风险。

我还不确定一点：当视觉编码器状态跨无限直播流持续传递时，误差和场景切换会不会造成长期污染？论文的小时级、百万 token 证据很强，但更长时间的状态重置、场景切换与故障恢复策略仍需要实测。

如果你在做长视频或流式多模态系统，我会优先借走两条思路：一是把“固定大小远程记忆 + 有界近程直读”当成视觉 backbone 的设计组合；二是把 query-independent 选择放在上下文化视觉特征之后，让一次编码和一次筛选服务多轮问题。至于是否完整复现这套训练，先别被 20B、5B、1M 小时推着走——用受控的小规模实验验证时序增益和端到端 prefill 收益，可能更划算。

这篇论文不是把 ViT 简单改成 causal mask，也不是单靠 token pruning 刷速度。它真正推进的是一条清晰的系统边界：**视觉编码器负责记住过去，选择器负责减少重复，语言模型只接收值得推理的证据。** 这个分工，我觉得比任何单项跑分都更有后续价值。

---

## 📚 相关公开工作

- [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)：KDA 与通道级衰减的直接前置工作。
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)：GDN 的 delta rule 与门控递归基础。
- [Mixture-of-Depths Attention](https://arxiv.org/abs/2603.15619)：MoTA 的跨源 key-value mixing 与 kernel 复用灵感来源。
- [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)：D2S-OPD 所借用的在线策略蒸馏框架。
- [SigLIP 2](https://arxiv.org/abs/2502.14786) 与 [NaViT](https://arxiv.org/abs/2307.06304)：分别对应多语视觉语义监督与原生动态分辨率输入背景。

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
