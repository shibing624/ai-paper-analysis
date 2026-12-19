# 十行损失函数，能否替代一整套内核工程？REINFORCE-K 稳住异步 RL

一个工具调用智能体可能要跑几十轮命令、读完输出再改代码，一条轨迹拖到 65k token；另一条简单请求却很快结束。同步 RL 必须等最慢的那条 rollout，训练卡就在旁边空着。改成异步以后，生成和更新可以同时跑，但新的麻烦立刻出现：训练端拿到样本时，模型已经向前走了几步，甚至同一个 token 在推理引擎和训练引擎里算出的概率都不一样。

我的第一反应是，这不就是 off-policy RL 吗，加重要性采样不就行了？问题恰恰在于：**均值修正对了，不代表单次更新不会爆炸**。少数极端权重足以带崩整个 batch。

REINFORCE-K 给出的答案很克制：保留不裁剪的重要性采样，再加一个由 $(\log w)^2$ 构成的 KL 正则项。没有拒绝样本，没有截断 ratio，也不要求重写 GPU kernel。

**核心摘要**：这篇论文盯住异步语言模型 RL 中很具体的失稳源——rollout 与学习器的概率错配。REINFORCE-K 用一项 KL 正则同时约束权重滞后和数值内核差异，并证明在 ratio 有界时，它能控制重要性权重的方差。1.5B 推理实验中，它的留出准确率为 56.8%，TII 为 56.6%；35B MoE 智能体的 TBLite solved@1 达到 62.2%，比基座高 14.7 个点。我觉得它最值钱的地方不是发明了新 RL 范式，而是把一项沉重的系统工程，压缩成十行左右的损失函数改造。

---

## 📖 论文信息

- **标题**：REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling
- **作者**：Jian Hu, Yifan Zhang, Binfeng Xu, Hao Zhang, Linglin Jing, Shaokun Zhang, Yunheng Zou, Huiying Li, Jan Kautz, Yi Dong
- **机构**：NVIDIA（论文正文署名；arXiv 摘要页未单列机构）
- **提交日期**：2026 年 12 月 17 日，v1
- **链接**：https://arxiv.org/abs/2612.27713
- **arXiv ID**：2612.27713

> 一个原文口径差异：arXiv 摘要页当前写的是 forward-KL，但 HTML 正文、公式（6）、算法和实验图均写 reverse-KL，且公式为 $D_{\mathrm{KL}}(\pi_\theta\|\mu)$。这篇解读按正文公式与实验设置展开。

---

## 🎯 异步训练真正难在哪：旧权重只是问题的一半

把当前学习器参数记作 $\theta_k$，生成 rollout 的旧参数记作 $\theta_v$。学习器评估旧参数时得到 $\pi_{\theta_v}$，推理引擎用同一组旧参数生成时得到 $\mu_v$。于是 log-ratio 可以拆成两部分：$\log(\pi_{\theta_k}/\pi_{\theta_v})$ 对应 **权重滞后**，$\log(\pi_{\theta_v}/\mu_v)$ 对应 **内核错配**。

权重滞后很好理解：数据来自旧策略，当前策略已经更新。内核错配更阴一点。即使参数完全相同，attention、矩阵乘法、归一化、MoE 路由和浮点归约顺序不同，也可能让两边输出不同概率。同步权重能消掉前一项，却消不掉后一项。

说到这里，几条技术路线就容易看清了。

| 路线 | 怎么处理错配 | 单 token 奖励更新是否无偏 | 主要代价 |
|---|---|---:|---|
| TIS、IcePop | 截断 ratio 或屏蔽极端 token | 否 | 用偏差换低方差，极端更新被直接改造 |
| Sample mask / seq mask | 丢弃整条高错配响应 | 否 | 保留样本变成被筛选的子分布 |
| Score centering | 减去采样分布下的平均 score | 否 | 在 $q$ 而非目标分布 $p$ 下计算协方差，还需 top-k 概率 |
| IS + TII | 对齐训练与推理内核，保留 IS | 是 | 内核移植和调优繁重，且不直接约束权重滞后 |
| REINFORCE-K | 保留 IS，惩罚 learner 相对 rollout 的偏移 | 奖励项是 | 引入软约束，$\beta$ 太大可能拖慢学习 |

TIS 的原始工作曾在混合推理/训练后端和量化 rollout 中展示过收益，所以这里不能把“某个压力实验里 TIS 崩溃”读成“TIS 普遍无用”。REINFORCE-K 真正挑战的是一个更窄也更实际的问题：在作者构造的大学习率、异步滞后和标准内核条件下，能不能既不丢弃修正信号，又不做内核对齐？

---

## 🧠 方法核心：不要改写 IS，直接拉住它最怕的方差

![图1：REINFORCE-K 与序列掩码、TII 的 KL 和留出准确率对比](https://www.mulanai.com/fs/files/1219_7aa4b966_fig_head.png)

*图1：三种方法都使用不裁剪 IS，policy lag 为 2。左图中，REINFORCE-K 的 rollout–learner KL 长时间贴近 TII，序列掩码则升到其约 40–70 倍；右图里，REINFORCE-K 与 TII 的五项留出基准 macro pass@1 接近，序列掩码在后段掉到约 51%–53%。图例和曲线颜色与论文原图一致。*

### 一项正则，覆盖两种错配

REINFORCE-K 的目标函数是：

$$\mathcal{L}(\theta)=-\mathbb{E}_{\mu}[A\,w(\theta)]+\beta D_{\mathrm{KL}}(\pi_\theta\|\mu),\qquad w=\frac{\pi_\theta(a_t\mid h_t)}{\mu(a_t\mid h_t)}.$$

前一项就是不做 clip 的 IS 策略损失，后一项把当前 learner 拉向实际生成这批数据的 rollout policy。这里的 $\mu$ 不是一直固定的参考模型；推理引擎每次拿到新权重，参考分布也跟着向前移动。因此它限制的是“当前 learner 比手里的旧数据跑远了多少”，不是把模型永久钉在初始策略附近。

精确计算这个 KL 需要每个位置的完整词表分布。工程上，作者采用 Schulman 的二阶近似，只需已采样 token 的 log-prob：$D_{\mathrm{KL}}(\pi_\theta\|\mu)\approx\mathbb{E}_{\mu}[\tfrac12(\log w)^2]$。这个估计在 ratio 接近 1 时近似两个方向的 KL，而且每个样本都非负。

这个选择挺巧。直接惩罚权重方差 $(w-1)^2$，其梯度会随 $w$ 二次增长；平方 log-ratio 的梯度只按 $\log w$ 增长。正则项自己不会再制造一根特别粗的梯度“鞭子”。

论文给出的核心 PyTorch 逻辑如下，实际实现要保留同样的归一化顺序：

```python
log_w = (logp - logq).masked_fill(mask == 0, 0.0)
pg = -adv * log_w.exp() * mask          # unclipped IS
kl = 0.5 * log_w ** 2                   # sampled-token KL estimate
pg = (pg.sum(1) / mask.sum(1)).mean()    # response mean, then batch mean
kl = kl.sum() / mask.sum()               # token mean over the batch
loss = pg + beta * kl                    # beta = 1e-3 in all experiments
```

不需要 reference model 的额外前向，不需要 top-32 token 分布，也不用知道错配来自旧权重还是 kernel。它只看引擎记录下来的 $\log q$ 和训练端已有的 $\log p$。

### 理论到底证明了什么

固定一个 history，令 $p$ 为 learner 的下一 token 分布，$q$ 为 rollout 分布。IS 利用 $qw=p$ 得到 $\mathbb{E}_q[wAs]=\mathbb{E}_p[As]$，所以奖励更新在单 token、单 history 的意义上无偏。但 $\operatorname{Var}_q(w)=\mathbb{E}_q[(w-1)^2]=\chi^2(p\|q)$，这个方差没有普遍上界。

作者令 $\varepsilon^2=\mathbb{E}_q[(\log w)^2]$，$\kappa(x)=(e^x-1)/x$。若所有 token 的 ratio 都落在 $[e^{-c},e^c]$，定理给出：

$$\kappa(-c)^2\varepsilon^2\leq \operatorname{Var}_q(w)\leq \kappa(c)^2\varepsilon^2.$$

当 ratio 介于 0.5 和 2 之间时，两个常数因子分别约为 0.52 和 2.08。直觉很朴素：$w$ 接近 1 时，$w-1$ 与 $\log w$ 几乎等价，所以平方 log-ratio 确实在测量 IS 权重方差。

别把它读成“完整策略梯度从此严格无偏”。KL 项本身会贡献额外拉力，无偏的是 **IS 奖励更新**；而且论文也明确保留了一个序列层缺口：这些方法都修正给定 history 下的 token，却没有把 rollout 产生的 history 分布完整重加权。理论还依赖 ratio 有界，并非对任意极端权重都提供同样紧致的全局保证。把这些边界说清楚，反而更能看出定理的用途——它解释的是正则为何能压住主要噪声源，不是一张无条件收敛证书。

---

## 🧪 实验一：35B 与 9B 智能体，难任务把差距拉开了

智能体实验使用 skill2env-lite 中 1,496 个已构建镜像的任务。智能体在容器里执行命令、读输出、写代码，35B 模型一个 episode 通常有 40–60 轮，上下文上限 65,536 token。每步 16 个 prompt、每个 prompt 8 条 rollout，policy lag 为 2。评测使用 TBLite 的 83 个留出任务，每题尝试 5 次，指标为 solved@1。

![图3：长程工具调用智能体实验](https://www.mulanai.com/fs/files/1219_874c0c30_fig_agen.png)

*图3：前两栏是 Qwen3.5-35B-A3B 的结果。按各方法最佳 checkpoint，基座为 47.5%，score centering 为 56.6%，SC + reverse KL 为 59.0%，序列掩码为 60.5%，REINFORCE-K 为 62.2%。后两栏是 9B dense 模型：序列掩码约 100 步后奖励坠落、KL 上冲，REINFORCE-K 的 KL 维持低位并持续到约 178 步。*

| 方法 | 35B 最佳 solved@1 | 相对基座提升 | 最佳平均 verifier reward |
|---|---:|---:|---:|
| Base model | 47.5% | 0 | 0.512 |
| Score centering | 56.6% | 9.1 个点 | 0.609 |
| SC + reverse KL | 59.0% | 11.5 个点 | 0.632 |
| IS + seq mask | 60.5% | 13.0 个点 | 0.651 |
| REINFORCE-K | 62.2% | 14.7 个点 | 0.666 |

这组结果里有个细节比排名更有意思：把同一个 reverse-KL 项加到 score centering 上，最佳成绩从 56.6% 到 59.0%，但把 KL 与 IS 配在一起到了 62.2%。正则负责限制偏移，IS 仍承担分布修正，两者不是互相替代。

9B dense 模型更像稳定性试金石。序列掩码前期 reward 领先，随后 KL 起飞，单步奖励在约十步内掉到 0；score centering 的 reward 从峰值 0.55 回落到第 110 步的 0.47；SC + reverse KL 在第 63 步后遇到一次大梯度更新，KL 跳升并终止，reward 停在约 0.39。REINFORCE-K 跑完 178 步，reward 从 0.43 升至峰值 0.61，第 100 步 checkpoint 的 solved@1 从基座 33.0% 提到 38.6%。

说实话，这比“又涨了两个点”更值得工程团队关注。弱模型、长轨迹、大学习率叠加时，能不能持续训练，往往比某次峰值更决定方法有没有用。

---

## 📊 实验二：受控推理任务，REINFORCE-K 几乎复刻 TII

受控实验训练 DeepSeek-R1-Distill-Qwen-1.5B，数据为 1,460 道 MATH 题；每批 32 个 prompt、每个 8 条响应，共 256 条 rollout。采样温度为 1.0，最多生成 8,192 token。评测覆盖 MATH-500、AMC23、OlympiadBench、Minerva、AIME 2025 共 1,516 题，另报 AIME 2026；每题采样 16 次计算 pass@1。

一个会让 baseline 很难受的设置是：AdamW 峰值学习率被故意设为 $3\times10^{-6}$，而作者测试里 $10^{-6}$ 的准确率更好。三个主对比的 policy lag 都是 2，REINFORCE-K 的 $\beta=10^{-3}$；除 IS + TII 外，其余都跑标准内核。

| 方法 | 内核 | KL，$10^{-4}$ 为单位 | 达到 reward 0.95 的步数 | 最佳步 | 留出准确率 | AIME 25/26 |
|---|---|---:|---:|---:|---:|---:|
| IS alone | 标准 | 617，失败 | — | — | — | — |
| TIS，cap 为 2 | 标准 | 86,000，第 821 步崩溃 | — | — | — | — |
| IcePop，保留 ratio 0.5–5 | 标准 | 98，第 1,586 步崩溃 | — | — | — | — |
| Score centering | 标准 | 4 | 1,858 | 5,000 | 56.2% | 29.1% |
| IS + seq mask | 标准 | 135 | 1,781 | 2,000 | 55.8% | 26.9% |
| IS + TII | 对齐 | 3 | 1,529 | 8,000 | 56.6% | 27.1% |
| REINFORCE-K | 标准 | 3 | 1,524 | 2,000 | 56.8% | 29.2% |

表里的失败行使用末尾 200 步窗口的 approximate KL，与其他方法第 5,000 步的 Bernoulli rollout–learner KL 不是完全相同的统计口径，不能拿 86,000 和 3 做严格倍数比较。作者也特意标了 dagger。这个细节容易漏，但我觉得必须保留。

![图4：不同修正方法在长训练中的稳定性](https://www.mulanai.com/fs/files/1219_af8032bf_fig_coll.png)

*图4：左栏 approximate KL 使用对数轴。裸 IS 在约 1,000 步后失控，TIS 与 IcePop 分别很快崩溃；序列掩码的 KL 在约 2,000 步后爬升。中栏训练 reward 与右栏 AIME 曲线给出对应后果：REINFORCE-K 和 TII 稳定，score centering 稳定但上升更慢，序列掩码后段准确率下滑。*

REINFORCE-K 在第 1,524 步达到 reward 0.95，TII 为 1,529 步，序列掩码多花 17%，score centering 多花 22%。第 2,000 步时，REINFORCE-K 已有 56.8% 留出准确率和 29.2% AIME；score centering 同期是 53.9% 与 25.9%，直到第 5,000 步才到 56.2% 与 29.1%。

这就是论文最有说服力的对照：REINFORCE-K 没有重写内核，却在最佳 checkpoint 上与 TII 基本打平。0.2 个点的留出差距和 2.1 个点的 AIME 差距不足以证明谁普遍更强，尤其原论文没有报告多种子误差条；真正站得住的是稳定性、收敛速度和实现成本同时接近或更好。

### 峰值 KL 比平均值更能暴露事故

![图6：各方法逐步 approximate KL 的峰值与中位数](https://www.mulanai.com/fs/files/1219_1f9bfd91_fig_peak.png)

*图6：横轴是相对于 IS + TII 全体步骤 KL 中位数的倍数，刻度为对数轴。短竖线表示各方法自身中位数，端点标记表示峰值。REINFORCE-K 的峰值是 3.5 倍，TII 为 4.7 倍；序列掩码为 580 倍，IcePop 为 1,400 倍，TIS 为 44,000 倍。*

平均曲线看起来平稳，可能只是少数尖峰被平滑掉。把 peak/median 单独画出来，才看见偶发极端更新有多危险。这个监控视角本身也很值得抄到训练面板里。

---

## 🔬 更大的 policy lag：正则和 TII 其实可以一起用

![图5：lag 16 与 lag 64 下的 KL 曲线](https://www.mulanai.com/fs/files/1219_48892c19_fig_lag.png)

*图5：左图在标准内核、lag 16 下，序列掩码的 KL 很快超过 $10^{-2}$，REINFORCE-K 低于 $10^{-3}$。右图在 TII、lag 64 下，单纯 IS + TII 的 KL 在约 2,000 步后持续漂移，加上 reverse-KL 后曲线保持平坦。*

标准内核、lag 16 时，序列掩码的 KL 最终是 REINFORCE-K 的 25–40 倍，而后者的训练 reward 仍在增长。TII、lag 64 时，IS + TII 在 2,000 步之后的 KL 是加正则版本的 2–7 倍；加正则后维持在 $5\times10^{-4}$ 到 $7\times10^{-4}$。两者留出准确率区间也接近：有正则为 55.8%–56.9%，无正则为 55.4%–56.5%。

所以别把 REINFORCE-K 和 TII 想成非此即彼。TII 从系统侧消除内核项，KL 正则从算法侧约束剩余漂移；lag 很大时，组合拳反而更合理。

---

## 🤔 我的判断：很漂亮的最小改造，但证据边界也很清楚

我觉得论文最扎实的地方，是把“偏差—方差—系统错配”三件事放在同一张分析框架里。mask 和 cap 并非神秘地失效，它们改变了估计量；score centering 控制了权重爆炸，却把期望留在采样分布 $q$ 上；TII 保持 IS 的精确性，但只处理内核项。REINFORCE-K 没有发明新的分布修正，而是给已有无偏估计量加了一个针对其方差的软约束。这是算法与工程结合得很干净的微创新，不是新的 RL 理论大厦。

不过，有几处我会保留意见。

主结果表的“最佳 checkpoint”是按五项留出基准的准确率选出来的，AIME 2026 没参与选择，但这五项本身参与了模型选择。因此 56.8% 更适合看成受控方法比较，不宜直接当成完全独立测试集上的无偏估计。论文没有多种子重复和置信区间，35B 智能体也只训练约 300 步；62.2% 很亮眼，却不能排除运行波动和短训练窗口的影响。

大学习率压力测试有合理性，因为它能加速暴露错配，但 TIS 第 821 步崩溃、IcePop 第 1,586 步崩溃都发生在这个特定设置里。换个学习率、batch、模型或错配幅度，排序可能变化。$\beta=10^{-3}$ 横跨三项模型和两个任务都能跑，是不错的工程信号；可论文没有做系统的 $\beta$ 扫描，也没有自适应调整方案。太大时，它会把 learner 过度拉向旧 rollout，学习自然变慢。

还有个地方我没完全看懂：正文用平方 log-ratio 估计 reverse KL，理论方差上界又部分借助 $D_{\mathrm{KL}}(q\|p)$ 表达，方向在推导中切换。二阶近似下两者接近，这没问题；但 ratio 很远时，近似误差和有界假设就变得关键。工程复现不能只盯一个 KL 数字，还要看最大 ratio、越界 token 比例和梯度范数。

论文也没有给出 REINFORCE-K 相对 TII 的端到端吞吐、显存和能耗实测。少一次 reference forward、无需内核移植很有吸引力，但“十行代码”是算法改动量，不等于完整系统收益已经被量化。

---

## 🔧 如果你要复现，重点不是把那五行抄进去

先把 loss reduction 抄对。奖励项是在每条响应内做 token mean，再对 response 做 batch mean；KL 项是对全 batch token 做 mean。两种平均混用会改变正则和奖励的相对尺度，$\beta$ 也就失去可比性。

再把 clipping 和 mask 配置核对清楚。论文的 REINFORCE-K 是 **不裁剪 IS + KL**，不是 PPO clip 之外再叠一项。如果保留原有 clip，复现的已经是另一个估计量。训练面板里建议同时记录 approximate KL、Bernoulli rollout–learner KL、ratio 最大值和分位数、KL 峰值/中位数、梯度范数与 reward；只看平滑后的平均 KL，很容易漏掉图6那种尖峰。

$\beta=10^{-3}$ 可以作为起点，不该当成普适常数。若 reward 上升变慢且 KL 被压得过低，可以减小；若 ratio 尾部和 KL 峰值持续增长，再增大。lag 很大时，不必急着拆掉已有 TII，论文的 lag 64 结果支持两者叠加。

我的收尾判断很简单：**如果你正在做异步 LLM RL，这个损失项值得马上做小规模对照；如果你期待它取代所有内核一致性和 off-policy 诊断，那就想多了。**它把默认值做得更好，却没有取消问题本身。

---

## 📚 公开资料与延伸阅读

- REINFORCE-K 原文：https://arxiv.org/abs/2612.27713
- REINFORCE Zero 项目页，TII 与不裁剪 IS 的前置方案：https://nvlabs.github.io/REINFORCE-Zero
- Yao 等，On the Rollout-Training Mismatch in Modern RL Systems，TIS 原始工作：https://nips.cc/virtual/2025/126728
- Marek 与 Ryabinin，Score Centering Stabilizes Off-Policy Reinforcement Learning：https://arxiv.org/abs/2609.20807
- Schulman，KL 散度采样近似说明：http://joschu.net/blog/kl-approx.html

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
