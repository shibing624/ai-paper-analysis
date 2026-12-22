# 九个大模型当评委，怎么算出来只剩两张独立票？Apple 泼向 LLM Jury 的一盆冷水

这两年做大模型评测，几乎所有团队都走过一条相似的弯路。

刚起步时，大家挑一个最强模型当裁判（LLM-as-a-Judge）。用着用着就慌了：单模型偏爱自己的输出、爱给长回答打高分、换个选项顺序还能翻供。怎么办？工程上的第一反应非常朴素——**搞陪审团投票**。把 GPT、Claude、Gemini 拉进同一个群，再配几个开源旗舰，凑个五人组甚至九宫格，多数表决。

花三倍、五倍甚至九倍的 API 钱，心里踏实了不少：这么多不同公司的模型坐在一起，总不可能同时看走眼吧？

说实话，我以前搭离线评估流水线也干过一模一样的事，甚至觉得这套配置挺稳妥的。直到刷到 Apple Machine Learning Research 的这篇论文《Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels》，看到核心数字那一刻，我直接愣住了。

---

## 核心摘要

多模型评审团之所以让人安心，靠的是一个默认假设：不同模型各自犯不同的错，多数投票就能把错对冲掉。Apple 研究者 Guneet Kohli 用 **Kish 等效样本量**与**孔多塞零模型**解剖了 7 大家族、9 个前沿大模型组成的评审团，结果扎心得很：9 个模型实际只提供 **2.18 张独立票**，损失了约四分之三的名义独立性；准确率比理想独立投票低了 **22.0 个百分点**，在所有测试集上都打平或输给单个最强评委，换聚合算法、调 prompt、加 CoT 全救不回来。这份硬核诊断书，能帮评测团队立刻省下大半冤枉钱。

---

## 论文基本信息

| 项目 | 信息 |
| --- | --- |
| 论文标题 | Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels |
| 作者与机构 | Guneet Kohli，Apple（Apple Machine Learning Research） |
| 发表日期 | 2026 年 5 月 28 日（arXiv: 2605.29800v1） |
| 原文链接 | [https://arxiv.org/abs/2605.29800](https://arxiv.org/abs/2605.29800) |

---

## 🎯 一、从 PoLL 到九模型投票：人多真的力量大吗？

聊这篇论文之前，顺手翻一下 LLM 评测这几年的老账。

2023 年 Zheng 等人提出 MT-Bench 和 LLM-as-a-Judge 范式之后，拿 GPT-4 打分很快成了行业标配。可单模型裁判毛病不少——Panickssery 等人（2024）证明大模型能认出自己的输出并偷偷偏袒自己，位置和长度偏好更是常见。于是 Verga 等人（2024）提出 **PoLL**（Panel of LLM Evaluators），用 Command R、Claude 3 Haiku、GPT-3.5 三个不同家族的小模型组团替代单个 GPT-4，成本砍掉七八倍，自偏好下降，和人类打分相关性还更高。从那以后，“跨家族多模型投票更靠谱”几乎成了默认共识。

这套直觉背后的靠山，是 1785 年的**孔多塞陪审团定理**（Condorcet Jury Theorem）：只要每个评委准确率高于瞎猜，且**彼此判断相互独立**，评审团越大，多数投票准确率就一路逼近 100%。

问题就卡在那个前提上：**彼此独立**。

你想想看，今天市面上的前沿大模型，虽然贴着 OpenAI、Anthropic、Google、Meta、Alibaba、Mistral、DeepSeek 七块牌子，吃的预训练语料和后训练对齐标准却高度重合。2025 年 ICML 上 Kim 等人测了 350 多个模型，发现在某些榜单上错题重合率高达 60%；同年 NeurIPS 最佳论文《Artificial Hivemind》干脆起名叫"**人工蜂巢思维**"（Artificial Hivemind），指出大模型跨家族输出同样高度趋同。

但这种趋同在 LLM-as-a-Judge 面板里到底吞掉了多少投票信息？多加几个评委值不值那份账单？Guneet Kohli 这篇论文第一次拿出了精确的尺子。

---

## 🧠 二、怎么给评审团做独立性体检？两大核心度量工具

这篇论文最值钱的资产，在我看来不只是那组扎心的数据，而是第 3.3 和 3.4 节给出的**两把诊断尺子**，任何团队今天下午就能拿去测自己的打标面板。

### 工具一：Kish 等效样本量 $n_{\mathrm{eff}}$ 与特征值校验

先讲一句直觉：请了 9 个评委，如果他们总在同一批题上同步翻车，扣掉“复读机水分”后，手里到底握着几张独立票？

作者从抽样统计学里请出了经典的 **Kish 设计效应公式**（Kish, 1965）。对第 $j$ 个模型，在 $N$ 道带真值的题上构造二值错误向量 $\mathbf{e}_j \in \{0, 1\}^N$（答错记 1，答对记 0），算出全部 $\binom{k}{2}$ 对模型的 Phi 相关系数 $\phi_{jk}$ 并取平均 $\bar{\phi}$：

$$n_{\mathrm{eff}} = \frac{k}{1 + (k - 1)\bar{\phi}}$$

看到这里，熟悉标注一致性的同行可能会问：为什么用 $\phi$ 而不是 Cohen's $\kappa$ 或 Krippendorff's $\alpha$？

作者的解释一针见血：$\kappa$ 类指标会把**类别基率**（prevalence）和**统计相关性**搅在一起；而在二值错误向量上，Phi 系数严格等于 Pearson 相关系数，精确刻画的就是直接拉垮多数投票方差收益的线性相关。

这个公式藏着一条冰冷的天花板：只要平均相关系数 $\bar{\phi} \gt 0$，哪怕把评委数 $k$ 堆到无穷大，独立票数也永远冲不破 $1/\bar{\phi}$。平均相关 0.4 时，拉来一万个模型也最多拿到 2.5 张独立票。

等等，Kish 公式默认每对评委的相关性差不多（**可交换性假设**）。万一面板里混了两个“双胞胎模型”，用平均值 $\bar{\phi}$ 算会不会失真？作者顺手补了一个不依赖可交换性的**特征值版本**：对 $k \times k$ 的 $\phi$ 相关矩阵求最大特征值 $\lambda_{\max}$，计算：

$$n_{\mathrm{eff}}^{\mathrm{eigen}} = \frac{k}{\lambda_{\max}}$$

两个极端一秒验证直觉：完全独立时相关矩阵是单位阵，$\lambda_{\max} = 1$，结果为 $k$；全是克隆体时 $\lambda_{\max} = k$，直接塌缩成 1。把两个版本对照着看，就能立刻确认平均值有没有被个别极端组合带偏。

### 工具二：孔多塞零模型与 Condorcet Gap

光报一个 $n_{\mathrm{eff}} = 2.18$ 还不够直观，业务方更关心准确率到底亏了多少个百分点。于是作者造了一套检验**条件独立**（conditional independence）的**孔多塞零模型**（Condorcet Null Model）。

高明之处在于它先把“题目本身太难”的因素剥离出去了。利用 ChaosNLI 每道题 100 名人类标注员的标签分布，作者按人类投票熵的三分位把题切成低、中、高三档难度桶（后文还测了 10 档敏感性），分别给每个模型在每档难度里拟合 $3 \times 3$ 混淆矩阵 $P(\hat{y} = c' \mid y = c, j)$，完整保留各模型的个性错法。接着在每道题上跑 10,000 次蒙特卡洛抽签：给定真值和难度桶，让 9 个评委各自按混淆矩阵**独立**投票，算出理论多数投票准确率。

**这个理论独立准确率减去真实面板多数投票准确率，就是 Condorcet Gap**。

只要落差依然巨大，就说明模型之间存在超出题目难度之外的错误绑定。作者还加了两道保险：在每个难度桶内把各模型错误向量独立打乱 10,000 次的分层置换检验（stratified permutation test），以及对半拆开互测混淆矩阵的折半交叉验证（split-half CV），彻底堵死过拟合质疑。

### 🔧 拿来即用：团队评测面板 Python 体检脚本

下面这段仅依赖 `numpy` 的脚本可以直接搬进你们的离线评估流水线。把线上 GPT、Claude、Gemini 等评委在黄金题上的预测喂进去，两秒钟就能打印出面板体检报告：

```python
import numpy as np


def audit_judge_panel(
    judge_preds: np.ndarray,
    gold_labels: np.ndarray,
    judge_names: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """
    评测多模型 LLM Judge 面板的独立性健康度（Kish n_eff + 特征值 n_eff）。
    judge_preds: shape = (k, n), k 个评委在 n 道题上的预测标签
    gold_labels: shape = (n,), 每道题的黄金真值标签
    """
    errors = (judge_preds != gold_labels[None, :]).astype(float)  # 1=错, 0=对
    k, n = errors.shape
    names = judge_names or [f"Judge_{i}" for i in range(k)]

    phi_mat = np.nan_to_num(np.corrcoef(errors), nan=0.0)
    upper_idx = np.triu_indices(k, k=1)
    phi_pairs = phi_mat[upper_idx]
    mean_phi = float(np.mean(phi_pairs))

    n_eff_kish = k / (1.0 + (k - 1) * mean_phi)
    asymptote = (1.0 / mean_phi) if mean_phi > 0 else float("inf")
    lambda_max = float(np.max(np.linalg.eigvalsh(phi_mat)))
    n_eff_eigen = k / lambda_max

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sub_phi = np.nan_to_num(np.corrcoef(errors[:, idx]), nan=0.0)
        boot_vals[b] = k / (1.0 + (k - 1) * np.mean(sub_phi[upper_idx]))
    ci_low, ci_high = np.percentile(boot_vals, [2.5, 97.5])

    max_idx = int(np.argmax(phi_pairs))
    i_max, j_max = upper_idx[0][max_idx], upper_idx[1][max_idx]
    ratio = n_eff_kish / k

    return {
        "k": k,
        "n_items": n,
        "mean_phi": round(mean_phi, 3),
        "n_eff_kish": round(float(n_eff_kish), 2),
        "ci_95": (round(float(ci_low), 2), round(float(ci_high), 2)),
        "n_eff_eigen": round(float(n_eff_eigen), 2),
        "lambda_max": round(lambda_max, 2),
        "independence_ratio": f"{ratio:.1%}",
        "asymptote_limit": round(asymptote, 2),
        "most_correlated_pair": (
            names[i_max], names[j_max], round(float(phi_pairs[max_idx]), 3)
        ),
        "diagnosis": "告警：独立性低于50%" if ratio < 0.5 else "健康",
    }
```

跑这份体检需要标多少道黄金题？论文附录 F 专门画了样本量收敛曲线：

![图1：等效独立票数随样本量 N 的收敛曲线](https://www.mulanai.com/fs/files/1221_ec6e908d_fig_conv.jpg)

*图1：论文 Appendix F 样本量收敛曲线（ChaosNLI-MNLI，每个 N \lt 1,000 取 100 次独立分层抽样，浅阴影为 95% 区间，深带为正负 1 倍标准差）。到 200 到 300 道题时估计值就已稳稳收敛在 2.18 附近。*

**200 到 300 道题就能摸清底牌**。这个门槛低到任何团队半天就能跑完，实在没必要闭着眼睛继续堆模型。

---

## 📊 三、九模型实证：花九份钱，买回 2.18 张独立票

来看主实验阵容。作者凑了横跨 **7 个模型家族的 9 个前沿大模型**，全部设为温度 0.0、用统一标准分类 prompt，在主力数据集 ChaosNLI-MNLI（按人类熵三分位抽样 1,000 题，真值为 100 名人类多数派）上的单模型错题率如下：

| 评委模型 | 所属家族 | ChaosNLI-MNLI 错题率 |
| --- | --- | --- |
| Qwen3-32B | Alibaba | 0.282（单模型最优） |
| Llama 4 Maverick | Meta | 0.299 |
| Claude Sonnet 4.5 | Anthropic | 0.317 |
| DeepSeek-V3 | DeepSeek | 0.321 |
| Gemini 2.5 Pro | Google | 0.324 |
| Llama 4 Scout | Meta | 0.332 |
| Mistral Large 3 | Mistral | 0.338 |
| GPT-4o | OpenAI | 0.354 |
| GPT-4o-mini | OpenAI | 0.356 |

先别意外单模型错题率在 30% 左右——ChaosNLI 按人类分歧度三分位抽样，塞满了不少人类自己都吵成一团的高熵题。真正的暴击，是把这 9 位选手凑在一起投票后的诊断结果：**Kish 等效独立票数** $n_{\mathrm{eff}} = 2.18$（95% CI $[2.07, 2.31]$），**特征值校验** $n_{\mathrm{eff}}^{\mathrm{eigen}} = 2.16$（$\lambda_{\max} = 4.17$，说明可交换性假设非常吻合），平均两两相关性 $\bar{\phi} = 0.391 \pm 0.111$（范围 $[0.161, 0.603]$），独立性保留比例只剩 **24.2 个百分点**。

付了 9 个模型的账单，损失了约四分之三的名义独立性，实际到手的信息量刚够两张出头的独立票。

### 极端化的错题分布：大家不仅一起错，还错得一样

如果 9 个评委真的彼此独立，每道题出错人数该集中在 2 到 4 人，9 人全错在 1,000 题里连 1 题都凑不出来。真实分布却完全拧巴了：

![图2：每道题出错评委人数的实测分布与独立预测对比](https://www.mulanai.com/fs/files/1221_2f36c394_fig_erro.jpg)

*图2：论文 Figure 1。横轴为单题出错评委数（0 到 9），左柱实测、右柱独立预测。实测分布严重堆向两端：290 题全对（29%），51 题全错（5.1%，独立模型预测不到 1 题）。*

**51 道题，来自 7 大家族的 9 个模型全军覆没**。翻开附录 J 的全错拆解更有意思：这 51 题里有 29 题（56.9%）其实在人类中有着过半明确共识；更离谱的是错误方向——**过度判成 contradiction 占了整整 51 个百分点**（`neutral -> contradiction` 14 题、`entailment -> contradiction` 12 题），可 contradiction 在真值里只占 16.5%。大家不仅栽在同一批坑里，连摔倒的姿势都整齐划一。

### Condorcet Gap 22.0 个百分点，连全票通过都靠不住

塞进孔多塞零模型，落差看得人头皮发麻：理论独立多数投票准确率约 **94.0 个百分点**，实际面板只有 **72.0 个百分点**，**Condorcet Gap 高达 22.0 个百分点**（95% CI $[19.5, 24.1]$）。

![图3：按面板投票熵分桶的 Condorcet Gap 对比图](https://www.mulanai.com/fs/files/1221_160f2e8f_fig_cond.jpg)

*图3：论文 Appendix C 分箱图。横轴面板熵（nats），红方块为控制难度后的独立理论准确率，蓝圆点为实际多数投票准确率（大小正比于样本量），垂直阴影线为落差，加权平均 22.0 个百分点。*

盯紧最左侧横坐标为 0 的点——那是 **9 个评委全票一致** 的 319 道题。工程里大家最爱把“全票一致”当免检金牌，可这里实际准确率只有 **90.9 个百分点**，翻车率高达 **9.1 个百分点**；独立投票下 9 个 68% 准确率的评委同时投错的概率只有 0.02% 左右，**真实翻车率比理论高出四百多倍**。

那这套缺口能怪题目太难吗？按人类熵分 3 档难度只解释了 **6.8 个百分点**；哪怕切细到 10 档难度，MNLI 上也只解释 13.5%，跨数据集依然有 **66 到 87 个百分点** 无法用难度洗白。分层置换检验 10,000 次里 **0 次**追上实测的 $\bar{\phi} = 0.391$（零分布均值 0.060，标准差 0.005，$z = 65.6$，$p \lt 10^{-4}$）；折半交叉验证过拟合比率为 0.997，几乎纹丝不动。

### 加人有用吗？第 6 到第 9 个评委几乎白花钱

![图4：等效独立票数随面板规模 k 的变化曲线](https://www.mulanai.com/fs/files/1221_a7233f7e_fig_scal.jpg)

*图4：论文 Figure 2。蓝点为所有子集组合实测均值，红虚线为 Kish 预测，灰线为完美独立对角线，阴影为同规模极值范围。曲线紧贴红线迅速躺平，渐近上限焊死在 2.6 左右。*

看附录 G 的逐级账本：前 5 个评委就已经拿走 9 模型面板全部独立性的 **90 个百分点**（$n_{\mathrm{eff}} = 1.96$ vs 2.18）；硬加第 6 到第 9 个评委，开销近乎翻倍，换回来的增量总共只有 **0.22 张独立票**，渐近天花板锁死在 $1 / 0.391 \approx 2.56$。

### 跨数据集复现与人类对照：单挑反而赢了群殴

换到 ChaosNLI-SNLI（三分类，换语料）和 ChaosNLI-AlphaNLI（二分类溯因推理，换任务范式），结果稳得吓人：

| 指标 | ChaosNLI-MNLI | ChaosNLI-SNLI | ChaosNLI-AlphaNLI |
| --- | --- | --- | --- |
| 任务类型 | 3 分类 NLI | 3 分类 NLI | 2 分类溯因推理 |
| Kish $n_{\mathrm{eff}}$（95% CI） | 2.18 [2.07, 2.31] | 2.35 [2.21, 2.51] | 2.48 [2.32, 2.69] |
| 平均两两相关 $\bar{\phi}$ | 0.391 | 0.354 | 0.328 |
| 9 模型面板准确率（%） | 72.0 | 77.7 | 88.7 |
| 最强单评委准确率（%） | 71.8 | **84.2** | **91.2** |
| 面板相对最强单评委 | 涨 0.2pp | **倒输 6.5pp** | **倒输 2.5pp** |
| Condorcet Gap（pp） | 22.0 [19.5, 24.1] | 14.0 [11.9, 16.1] | 7.6 [6.0, 9.1] |
| Krippendorff's $\alpha$ | 0.550 | 0.546 | 0.577 |
| 人类评审团 $n_{\mathrm{eff}}$ | 5.79 | 4.78 | 4.03 |
| 置换检验 $p$ 值 | $\lt 10^{-4}$ | $\lt 10^{-4}$ | $\lt 10^{-4}$ |
| 折半验证比率 | 1.00 | 0.96 | 1.00 |

MNLI 上面板只比单个 Qwen3-32B 高 0.2 个百分点，完全落进 11 道平票（1.1%）的随机波动里；到了 SNLI 和 AlphaNLI，单个最强评委直接反杀面板 **6.5 个百分点**（Claude Sonnet 4.5 的 84.2 对 77.7）和 **2.5 个百分点**（91.2 对 88.7）。

再看人类对照：人类面板的 $n_{\mathrm{eff}}$ 达到 **5.79、4.78、4.03**，差不多是 LLM 的两倍；而 LLM 面板的 Krippendorff's $\alpha$ 全部低于标注科学的 0.667 门槛。

### 跨家族热力图与留一法：踢掉旗舰，分数反而涨了

会不会是因为面板里有两个 OpenAI、两个 Meta 才拉高了相关度？看附录 B 的 $9 \times 9$ 热力图就知道并非如此：

![图5：9 个大模型评委的两两错误相关系数矩阵热力图](https://www.mulanai.com/fs/files/1221_5d0820f4_fig_phi_.jpg)

*图5：论文 Appendix B 两两错误相关系数热力图（按层次聚类重排）。颜色越深代表两款模型越容易同步犯错，相关度前三名清一色都是跨家族组合。*

同家族配对（OpenAI 内部 0.437、Meta 内部 0.435）只比跨家族均值（0.389）高了微不足道的 **0.047**。相关性最高的前三对全是跨家族：Claude Sonnet 4.5 × Gemini 2.5 Pro 飙到 **0.603**，GPT-4o × Claude Sonnet 4.5 达到 **0.588**，Mistral Large 3 × DeepSeek-V3 也有 **0.564**；最低的一对反而是 Gemini 2.5 Pro × Llama 4 Scout（0.161）。如果每个家族只留最强 1 个组成纯跨家族 7 模型精英团，$n_{\mathrm{eff}}$ 甚至反降到 **1.93**——头部强模型更容易在同样的难题上抱团阵亡。

留一法（附录 H）更是反直觉：**把 Gemini 2.5 Pro 踢出评审团，准确率反而涨了 1.3 个百分点**（72.0% 到 73.3%，95% CI $[+0.1, +2.6]$）；9 个评委里踢掉 6 个都能提分，只有踢掉 Qwen3-32B、Llama 4 Maverick、Llama 4 Scout 这三个会扣分。Austen-Smith 与 Banks（1996）预言的“正相关投票里加人反而害死集体”，在 LLM 评审团上坐实了。

---

## 🧪 四、换算法、改 Prompt、加 CoT、升温度：为什么全救不了？

看到这儿，工程师的直觉肯定会反击：换更聪明的聚合算法（Dawid-Skene、加权投票、逆相关优化）行不行？或者改 prompt、升温、加 CoT 打破复读机效应行不行？

作者把这两条路全试了一遍，答案是：**全哑火**。

### 聚合算法负结果：开了上帝视角最多也只补 11%

作者对比了简单多数投票、无监督 **Dawid-Skene EM**（1979）、5 折交叉验证准确率加权（偷看了真值，带 Oracle 优势），以及用 $\phi$ 矩阵逆求最优权重的 **Markowitz 逆相关加权**（同样 5 折 CV）。汇总正文 Table 5 与附录 I 的数据（单位均为准确率百分比）：

| 聚合方法 | 需要真值 | MNLI | SNLI | AlphaNLI | RewardBench |
| --- | --- | --- | --- | --- | --- |
| 简单多数投票 | 否 | 72.0 | 77.7 | 88.7 | 92.7 |
| Dawid-Skene EM | 否 | 70.7 | 77.6 | 89.5 | 92.7 |
| 准确率加权（5 折 CV） | 是（Oracle） | 72.2 | 77.7 | 88.7 | 92.7 |
| Markowitz 逆相关加权（5 折 CV） | 是（Oracle） | 72.4 | 78.4 | 86.2 | 94.1 |
| **最强单评委** | — | 71.8 | **84.2** | **91.2** | **95.5** |
| 孔多塞独立预测上限 | — | 94.0 | 91.7 | 96.3 | 99.5 |

结果相当惨烈。无监督 Dawid-Skene 在 MNLI 上反跌到 **70.7 个百分点**——评委高度抱团犯错时，EM 会把集体错误当真值，反过来惩罚少数清醒的模型。就算开了 Oracle 上帝视角做 5 折交叉验证加权，所有稳定方法在四个数据集上最多也只填平 **11 个百分点** 比例的 Condorcet Gap（最高是 AlphaNLI 上 Dawid-Skene 填平 10.5%）。Markowitz 逆相关加权虽然在 RewardBench 填了 20.6%（94.1），但在 AlphaNLI 直接过拟合跌到 **86.2**，输给傻瓜多数投票；而且在 SNLI、AlphaNLI、RewardBench 三个任务上，最强单评委（如 RewardBench 上 Claude Sonnet 4.5 的 95.5）把全部聚合算法按在地上摩擦。

道理其实很硬核：**输入里总共就只有 2.2 张独立票，再精巧的加权、EM、stacking 甚至去混杂框架 CARE，也不可能凭空变出第三张独立视角**。

### Prompt、温度、CoT 与 RewardBench：加思维链反而更糟

再看第 4.6 节的稳健性验证（1,000 题 MNLI 变体 + 1,000 题 RewardBench 成对偏好，采用官方 MT-Bench v2 模板与 A/B 位置随机化）：

| 实验条件 | Kish $n_{\mathrm{eff}}$（95% CI） | 平均相关 $\bar{\phi}$ | 面板准确率（%） | Condorcet Gap |
| --- | --- | --- | --- | --- |
| 基线设置（$T = 0$） | 2.18 [2.07, 2.31] | 0.391 | 72.0 | 22.0pp |
| 改写 Prompt 表述 | 2.17 [2.05, 2.30] | 0.394 | 72.5 | 21.5pp |
| 反转标签顺序 | 2.15 [2.03, 2.27] | 0.399 | 72.9 | 21.3pp |
| **开启 Chain-of-Thought** | **1.94** [1.85, 2.04] | **0.456** | **69.2** | **22.3pp** |
| 升温至 $T = 0.5$ | 2.17 [2.06, 2.30] | 0.393 | 71.8 | 21.9pp |
| RewardBench 成对偏好 | 1.99 [1.83, 2.20] | 0.440 | 92.7 | 6.8pp |

改 prompt、反转标签（排除了位置偏差主因）、升温到 0.5，$n_{\mathrm{eff}}$ 全都死死钉在 2.15 到 2.18。最扎心的是 **Chain-of-Thought**：开了思维链以后，$\bar{\phi}$ 反而从 0.391 暴涨到 **0.456**，$n_{\mathrm{eff}}$ 跌破 2 砸到 **1.94**，准确率从 72.0 掉到 **69.2**。大家后训练学的是相似的推理模板，写长推理等于诱发集体沿着同一条逻辑滑坡滑到底，把共同错误放大了。

而切到主流的 **RewardBench 成对偏好评测**，9 模型面板依然只剩 **1.99 张独立票**（$\bar{\phi} = 0.440$），且同家族相关性比跨家族高出 0.109，面板 92.7% 同样打不过 Claude Sonnet 4.5 单挑的 95.5%。

---

## 🔗 五、放在学术脉络里看：它和 PoLL 到底打不打架？

不少人会纳闷：2024 年 PoLL 刚说陪审团赢了单模型，今天怎么又说面板输了？把近三年关键工作排成一张表，答案一目了然：

| 代表工作 | 核心问题 | 关键结论 | 与本篇的关系 |
| --- | --- | --- | --- |
| Zheng et al. (2023) | 建立 LLM-as-a-Judge | GPT-4 与人类一致率超 80%，但有位置、长度、自偏好偏差 | 奠定范式，引出单评委偏差痛点 |
| Panickssery et al. (2024) | 自识别与自偏好 | 模型能认出自己文本并线性抬高评分 | 解释为何不能让同模型既当选手又当裁判 |
| Verga et al. (2024) PoLL | 小模型跨家族陪审团 | 3 个小模型打赢单评委均值与特定场景 GPT-4，省钱 7 到 8 倍 | 对比**平均单评委**，靠拼盘压低弱模型方差与自偏好 |
| Kim et al. (2025, ICML) | 350+ 模型错误相关 | 同错重合率最高 60%，越强模型越相关，同系裁判虚高同系分 | 宏观证实跨模型强相关 |
| Jiang et al. (2025, NeurIPS) | 开放式同质化 | 提出人工蜂巢思维，跨家族输出趋同、高分歧题校准差 | 定性揭示同质化，本篇用 $n_{\mathrm{eff}}$ 精准定量 |
| Dorner et al. (2025, ICLR) | 评测缩放理论上限 | 裁判不强于被测模型时，去偏最多省一半人类标注 | 理论侧上界，与本篇聚合负结果互证 |
| **Kohli 2026 本篇** | 评测团独立性与聚合极限 | 9 模型仅 2.18 独立票，Condorcet Gap 22pp，聚合最多补 11% | 把相关误差落地到多数投票落差，给出可复用体检尺子 |

其实它俩完全不冲突。PoLL 对比的是**平均单模型**，拿便宜小模型组团压低单个弱模型的怪癖与自偏好，图的是性价比；而本篇对比的是**最强单评委**与**理想独立上限**，揭示在高相关下堆大面板会把最强评委的正确信号稀释掉。合起来看，多模型 Jury 是**降本与压制自偏好的权宜手段**，绝不是**无限叠加可靠性的银弹**。

---

## 🤔 六、批判性审视：这篇论文有哪些没讲透的地方？

坦率的讲，这篇论文的统计严谨度在我今年读过的评测论文里排得上前几——特征值双校验、分层置换、折半防过拟合，还刻意避开带 LLM 合成真值的 RewardBench 2 改用纯人类真值的 RewardBench 1，挑不出什么低级毛病。

不过站在工程落地视角，有三处局限必须挑明。

### 1. 主阵地是分类与二选一，开放式 Rubric 和代码评判一样吗？

四个实验（三个 ChaosNLI + RewardBench）归根结底都是离散分类或成对二选一。说实话，这块我也不是特别确定——换成真实业务里最高频的**开放式长文本细粒度 Rubric 打分**，或者**代码审查与 Agent 执行轨迹评判**，误差相关性还会稳在 0.35 到 0.45 吗？

我猜会分化：在“爱分点、爱客气、爱长文”这类审美风格上，相关性可能更高；但在“有没有揪出第 40 行边界条件 Bug”这类硬核核验上，不同模型的长上下文注意力与推理盲区未必像 NLI 那样高度叠合。最稳妥的办法，别直接套用 `2.18` 这个数字，拿前面那段 Python 脚本在自家业务黄金集上实测一遍。

### 2. 人类对照的 2 倍优势，其实带了一点抽样光环

正文 Table 3 里人类 $n_{\mathrm{eff}}$ 高达 5.79 / 4.78 / 4.03，看起来把大模型甩开一条街。但我扫了一眼第 4.5 节的脚注 1，忍不住皱眉：**人类 $n_{\mathrm{eff}}$ 并不是追踪 10 位固定人类标注员的真实错误相关性算出来的**。

因为 ChaosNLI 只公开了每道题 100 人的聚合票数分布、没留标注员 ID，作者只能退一步假定人类可交换，直接从聚合分布里独立抽 10 票来估算。这就把人类标注员跨题目的群体性偏见（共同文化背景、偷懒惯性）悄悄抹掉了大半，等于给大模型算“真刀真枪的个体相关”，给人类算“抽样模拟的乐观上界”。人类真实多样性大概率高于当前 LLM，但真拉 10 个固定真人逐题对账，差距未必有纸面上两倍那么大。此外，高熵题用 100 人多数派当绝对真值也略显粗糙（好在附录 D 用 TV distance 和对称 KL 散度补了分布对齐验证，态度很诚实）。

### 3. 跨家族为何比同家族还像？根因藏在供应链里

为什么 Claude × Gemini 相关度冲到 0.603、超过 OpenAI 内部和 Meta 内部？把 9 个模型的底细摊开，其实三层根因呼之欲出：预训练语料高度同源（Common Crawl、维基、GitHub、公开教材反复复用）；闭源旗舰与开源后起之秀之间存在隐性的合成数据蒸馏闭环；再加上后训练 RLHF 偏好指南高度趋同，把所有前沿模型都训成了同一副“谨慎保守、爱抓逻辑茬”的考官性格——这正好解释了为什么 51 道全错题里一半都在过度判成 contradiction。**换厂商 Logo，换不来认知多样性**。

---

## 💡 七、给工程团队的落地建议：评测预算该花在哪儿？

合上论文回到现实账本。如果你正在搭建离线评测、数据清洗或 RLAIF 打标流水线，这篇论文能帮你立刻省下冤枉钱。

与其把预算拆碎去养 5 个、9 个大模型搞“多模型陪审团”，不如把资源重构成一套**三层异构评测架构**。主力层直接押注**单个最强评委**，把省下来的 token 预算用来打磨细粒度评分标准和少样本锚点，避免弱模型稀释强模型信号；独立信号层重点接入**确定性规则、代码单测、沙箱执行与外部检索校验**——真正和 LLM 误差相关系数接近 0 的独立评委，从来不是另一家公司的 Transformer，而是编译器和执行器；校准层则拿出零头预算精标 **200 到 300 道人类黄金锚点**，既做日常回归，又定期跑一遍前面第 2 节的 $n_{\mathrm{eff}}$ 体检脚本。

如果业务确实需要规避“自家模型评自家模型”的自偏好而保留小面板，守住三条红线就够了。规模卡死在 **3 到 5 个**，超过 5 个纯属烧钱；选搭档先跑 250 题算两两 $\phi$ 矩阵，挑相关性最低、能力接近的组合，一旦测出 $n_{\mathrm{eff}} / k \lt 0.5$ 就立刻预警，别指望换 Dawid-Skene 或加 CoT 续命；最关键的一条，彻底戒掉“全票一致等于绝对正确”的幻觉——9 模型全票通过照样有 9.1% 的翻车率，高风险业务对全票池同样要做比例抽检。

---

## 写在末尾

这篇论文没有炫酷的新架构，也没有刷榜曲线，却用两把干净利落的统计尺子，把行业里习以为常的“多模型投票安全感”量出了真实含金量。

当你以为花 9 份钱买回 9 份独立意见时，实际上只是付了 9 倍账单，听一个披着 7 家不同外衣的复读机把同一个盲区念了 9 遍。真正可靠的评测体系，靠的不是往群里拉更多相似的大模型，而是引入真正按不同机制运转的独立验证源。手头正跑着多模型打标流水线的团队，今天就可以把上面的脚本复制过去跑 250 道黄金题——看看你花大价钱养的评审团，手里到底握着几张真票。

---

## 参考文献

1. Guneet Kohli. *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels*. arXiv:2605.29800, 2026.
2. Pat Verga, Sebastian Hofstätter, Sophia Althammer, et al. *Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models (PoLL)*. arXiv:2404.18796, 2024.
3. Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS 2023.
4. Arjun Panickssery, Samuel R. Bowman, Shi Feng. *LLM Evaluators Recognize and Favor Their Own Generations*. arXiv:2404.13076, 2024.
5. Elliot Kim, Avi Garg, Kenny Peng, Nikhil Garg. *Correlated Errors in Large Language Models*. ICML 2025.
6. Liwei Jiang, Yuanjun Chai, Margaret Li, et al. *Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)*. NeurIPS 2025 (Best Paper Award).
7. Florian E. Dorner, Vivian Yvonne Nastl, Moritz Hardt. *Limits to Scalable Evaluation at the Frontier: LLM as Judge Won't Beat Twice the Data*. ICLR 2025 (Oral).
8. Yixin Nie, Xiang Zhou, Mohit Bansal. *What Can We Learn from Collective Human Opinions on Natural Language Inference Data? (ChaosNLI)*. EMNLP 2020.

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
