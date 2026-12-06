# 投机解码不该只赌接受长度：SpecRouter 用 0.58M 参数选对 Drafter

> **核心摘要**：同一个投机解码器不可能永远最快：重复文本适合复制，新文本更适合神经草稿，而 batch 一大，昂贵的树验证又可能从加速器变成负担。SpecRouter 把「能产生多少确定 token」与「在当前机器上花多少时间」拆开，用 0.58M 参数预测前者、在线校准后者，每次只运行单位提交 token 成本最低的 drafter。它在 16 类负载上取得 2.75× 和 2.95× 解码加速，胜过固定 EAGLE-3、阈值混合器与在线赌博机。真正打动我的不是又造了一个草稿模型，而是它把多 drafter 选择变成了可离线监督、可跨部署复用的控制问题。

## 论文信息

- **英文标题**：SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding
- **作者**：Shrenik Bhansali, Kumar Gaurav, Amol Ambardekar, Saptarshi Mitra, Karthik Vijayan, Larry Heck
- **机构**：Georgia Institute of Technology；Microsoft；University of California, Irvine
- **提交时间**：2026 年 12 月 1 日，v1
- **论文链接**：https://arxiv.org/abs/2612.00644
- **HTML 全文**：https://arxiv.org/html/2612.00644v1

小注：arXiv 摘要页当前部分摘要文字把方法称为 ReFit，而题名与 HTML 正文统一使用 SpecRouter。这里按完整正文称它为 SpecRouter。

---

## 一个反直觉现象：接受最长的 drafter，不一定最快

你部署了一套 EAGLE-3，单请求测试很漂亮。换成批量服务后，速度却掉下来了；换上便宜的复制式 drafter，某些编辑任务又一骑绝尘。该信接受长度，还是信 GPU 计时？

SpecRouter 的回答很直接：**都别单独信，直接优化每提交一个 token 要花多少时间。**

投机解码的基本循环并不复杂。轻量 drafter 先猜一段 token，目标模型用一次前向验证；猜中的前缀被提交，猜错的位置由目标模型纠正。输出分布不变，省掉的是目标模型逐 token 解码的串行轮次。

麻烦在于，「drafter」不是单一物种：

| Action | 候选从哪里来 | 擅长什么 | 容易吃亏的地方 |
|---|---|---|---|
| N-gram | 当前请求历史里的匹配片段 | 短重复、模板化内容 | 没有匹配时几乎帮不上忙 |
| SAM | 请求内后缀匹配与复制 | 文档编辑、长段重复 | 面对新内容时提交很短 |
| Draft LM | 独立小语言模型 | 通用新文本 | 每次自回归起草都要付钱 |
| EAGLE-3 | 利用目标模型特征生成草稿树 | 新文本与通用生成 | 树验证在大 batch 下不便宜 |
| Target only | 不起草，目标模型自己走一步 | 所有候选都不划算时兜底 | 没有投机收益 |

我的第一反应是：这不就是给 drafter 再加一个路由器吗？但论文把两个经常被搅在一起的量拆开了。**Payoff** 是当前前缀下，某个 action 若被选中，验证后会提交多少 token；**Cost** 是起草、验证、缓存追赶和路由本身一共花多少时间。前者主要看接下来的文本，后者主要看硬件、batch 和缓存状态。

这一步拆分，是整篇论文最值钱的地方。

---

## SpecRouter：先给所有 action 估价，再只运行一个

![图1：SpecRouter 的预测、计价与单 action 执行流程](https://www.mulanai.com/fs/files/1206_644128a1_fig-meth.jpg)

*图 1：目标模型处理完前缀后，隐藏状态 $h_n$ 与前缀统计进入 payoff predictor；五个 action 同时得到预测提交长度，再由成本模型换算成 cost/token。示意图中 SAM 的比值最小，于是只有 SAM 起草。目标模型一次验证后提交 $r,a,b$，丢弃后续不匹配候选，并在新位置重新路由。图中的条形仅用于解释流程，不是实验数值。*

路由器每轮并不把所有 drafter 都跑一遍。它只做一次很轻的打分，选中一个 action，随后照常验证。预测器评分只需 **0.37 ms/block**，占解码时间 0.66%，而且论文的端到端计时包含了这笔开销。

### 目标函数：不是 token 越多越好

对 action $a$，设真实提交长度为 $L_a(x_{1:n})$，当前执行状态为 $s$，完整耗时为 $C_a(s)$。局部目标就是：

$$
q_a(s)=\frac{C_a(s)}{L_a(x_{1:n})},\qquad
a_t=\arg\min_{a\in\mathcal A}\frac{\widehat C_a(s_t)}{\max(1,\widehat L_a(x_{1:n_t}))}.
$$

Target-only 的 $L$ 固定为 1；其他输出经过 $1+\operatorname{softplus}$，保证预测长度至少为 1。分母截断到 1，则避免异常预测把比值弄得失控。

你想想看，一个复制 action 只提交 3 个 token，但几乎不要钱；另一个神经 drafter 提交 6 个，却要跑昂贵的起草与树验证。只比较 3 和 6，答案必然是错的。

![图4：成本与收益的几何解释](https://www.mulanai.com/fs/files/1206_932ffc99_fig-deci.jpg)

*图 4：横轴是预测提交 token 数，纵轴是以 target-only step 归一化的成本。从原点连向各 action，斜率越小越划算。左图里，文本从复制片段进入新内容时，action 主要沿横轴移动，最佳选择由 SAM 转向 EAGLE-3；右图里，batch 从 1 增到 16，成本沿纵轴变化，EAGLE-3 相对 target-only 的成本比从 1.76 升至 2.30，最佳选择转向 SAM。除 EAGLE-3 的 A40 实测成本外，其余坐标是示意。*

还有一个很干净的性质：如果新 GPU 把所有 action 的成本同乘一个正数，路由结果完全不变。只有**相对成本**改变，选择才改变。这就是 payoff predictor 能跨硬件复用的理论支点。

### 离线标签：不用在服务中试探，也能知道「没选的那个会怎样」

一般情况下，只运行被选 action，就看不到其他 action 的收益。SpecRouter 利用了确定性投机解码的一个好性质：只要 proposal 是已提交前缀的确定性函数、drafter 状态能同步到该前缀，greedy verification 下无论选谁，最终输出都是同一条目标模型贪心轨迹 $y^\star$。

于是，离线沿这条轨迹走到每个前缀，把所有 action 分别展开，再与后续的 $y^\star$ 对齐，就能得到完整的标签向量。某个 action 在实际策略中从未被选，也不影响它拥有精确标签。

这件事把在线探索问题变成了普通监督学习。没有「为了试一个差 drafter 而牺牲线上延迟」的训练税。

采样场景也有对应推导。若 root $r$ 已从目标分布采样，确定性 proposal 为 $d_{1:K}$，投机采样对 draft token $d$ 的接受概率采用经过温度与 top-p/top-k 截断后的目标概率 $p_T(d)$，那么期望提交长度可一次 teacher-forced target pass 算出：

$$
\mathbb E[L_a\mid x_{1:n},r]
=1+\sum_{k=1}^{K}\prod_{i=1}^{k}p_T(d_i\mid x_{1:n},r,d_{\lt i}).
$$

对于树草稿，把求和换成对树节点求和、乘积换成根到该节点路径上的乘积即可。作者在 4 种采样设置、4 个 drafter、200 个前缀上，用每点 32 次 Monte Carlo 验证，闭式结果与模拟均值的偏差在 0.9% 以内。

### 0.58M 参数预测器，怎么训练

Llama 版本读取目标模型第 16、29 层的输入，各自从 4096 维压到 32 维；Qwen3-8B 则读取第 18、33 层。外加 8 个前缀统计：N-gram 匹配长度及其对数、重复指示、已生成前缀长度及其对数、上下文长度及其对数、prompt 长度。

两层宽度 512 的 ReLU MLP 输出各 action 的 payoff，共 **583,237 个参数**，无 dropout。它不运行候选 proposal，也不读取未来验证结果，只复用目标模型已经算出的状态。

训练目标有两部分：Huber 回归让预测值仍是可解释的 token 数；决策项用 soft selection 加权真实的 cost/token，让「会导致错误路由的误差」受到更多关注。训练使用 AdamW，学习率 0.003、weight decay 0.001、batch size 8192，每轮最多 60 个 epoch，patience 为 20，Huber delta 为 2，回归权重 16，路由温度 0.8。

还有一个细节挺实在：提交 $k$ 个 token 后，路由器会跳过中间位置，直接在 $k$ 个位置之后决策。均匀使用所有前缀训练，和真实策略遇到的决策点并不一致。两轮 causal refitting 重新加权当前策略实际到达的位置，类似 DAgger 的数据聚合思想。

成本侧则单独拟合。单请求主实验把成本写成上下文长度、cache catch-up 的线性函数，带共享斜率和 workload intercept；批处理部署用非负最小二乘拟合上下文、缓存追赶与 proposal 长度，不依赖 workload 身份。未被选中的神经 drafter 保留权重，下一次选中时追赶已提交前缀，这段时间也计入成本。

同步 batch 中，每条请求仍单独预测 payoff，但整个 batch 每轮共享一个 action：分子是整个 batch 的成本，分母是所有活跃请求的预测提交长度之和。复制只有在足够多请求都能受益时才会胜出。

---

## 实验：16 类负载上，路由超过「每个负载事后选最强固定项」

### 设置是否扎实

主实验使用 Llama-3.1-8B-Instruct 和 Qwen3-8B，A40 48GB，batch size 1，greedy decoding，最多生成 256 token；Qwen 默认关闭 thinking。16 类负载覆盖编辑、代码、工具调用、SQL、多跳问答、长文摘要与聊天，每类 100 条独立测试请求，共 1600 条。

五个 action 的配置也写得很清楚：N-gram 最长 8 token，SAM cap 64，Draft LM 起草 8 token，EAGLE-3 使用 32/8/4 树。固定策略与路由器共享同一套实现。Llama 预测器使用 10,000 条来源均衡的训练请求，测试集不参与拟合与 checkpoint 选择。

主结果是 decode-only speedup，包含路由、proposal、verification 和状态维护，不含 prefill；先对每个 workload 汇总，再做无权宏平均。3 个训练 seed 各做 3 次计时，置信区间同时考虑两类波动。这个口径比挑一次最快运行诚实得多。

| 方法 | Llama-3.1-8B | Qwen3-8B |
|---|---:|---:|
| 固定 EAGLE-3 | 2.12 [2.10, 2.14] | 2.33 [2.31, 2.35] |
| SuffixDecoding-style 阈值 | 2.52 [2.50, 2.55] | 2.74 [2.73, 2.74] |
| HVD-style 阈值 | 2.55 [2.47, 2.66] | 2.85 [2.77, 2.95] |
| **SpecRouter** | 2.75 [2.73, 2.78] | 2.95 [2.92, 2.98] |
| 每负载最佳固定项，事后选择 | 2.53 | 2.71 |
| 局部事后参考，不可部署 | 3.08 | 3.31 |
| 调参后的固定 EAGLE-3 | 2.22 | 2.53 |
| **调参后的 SpecRouter** | **2.83** | **3.14** |

相对固定 EAGLE-3，SpecRouter 的宏平均加速比提高 30% 和 27%。所有 action 都在验证集调过草稿长度、SAM cap 或树形后，优势仍有 27.5% 和 24.2%。所以这不是「拿没调好的 baseline 衬托路由器」。

### 逐负载看，优势来自互补，而不是某一个异常值

下面把每类负载中最快的固定 action 与 SpecRouter 放在一起。数值全是相对 target-only 的解码加速比。

| Workload | Llama 最佳固定项 | Llama SpecRouter | Qwen 最佳固定项 | Qwen SpecRouter |
|---|---:|---:|---:|---:|
| Delegate-52 | SAM 1.88 | 2.68 | EAGLE-3 2.44 | 2.61 |
| FineEdit | SAM 4.74 | 5.85 | SAM 8.05 | 10.11 |
| RepoBench | SAM 1.87 | 2.15 | SAM 1.57 | 1.94 |
| SWE-Bench | EAGLE-3 1.87 | 2.13 | EAGLE-3 2.12 | 2.23 |
| Magicoder | EAGLE-3 3.14 | 3.27 | EAGLE-3 2.58 | 2.64 |
| MBPP | EAGLE-3 3.52 | 3.59 | EAGLE-3 2.80 | 3.00 |
| BFCL | Draft LM 1.38 | 1.63 | EAGLE-3 1.96 | 2.25 |
| Spider | EAGLE-3 2.04 | 2.10 | Draft LM 1.71 | 1.87 |
| HotpotQA | EAGLE-3 3.25 | 3.35 | EAGLE-3 2.89 | 3.00 |
| MuSiQue | SAM 1.67 | 1.93 | EAGLE-3 2.70 | 2.75 |
| 2WikiMHQA | EAGLE-3 3.05 | 3.16 | EAGLE-3 2.81 | 2.92 |
| InfiniteBench | SAM 1.16 | 1.19 | EAGLE-3 2.00 | 2.21 |
| CNN/DM | EAGLE-3 2.51 | 2.54 | EAGLE-3 2.13 | 2.13 |
| GovReport | SAM 1.66 | 1.73 | EAGLE-3 2.64 | 2.62 |
| Alpaca | EAGLE-3 3.40 | 3.36 | EAGLE-3 2.63 | 2.61 |
| MT-Bench | EAGLE-3 3.26 | 3.34 | EAGLE-3 2.34 | 2.38 |

SpecRouter 在 Llama 的 16 类中赢过事后最佳固定项 15 次，在 Qwen 中赢 13 次、平 1 次、输 2 次。FineEdit 的 10.11× 很抢眼，但剔除它以后，SpecRouter 仍达 2.54× 和 2.48×，对应的事后最佳固定项只有 2.38× 和 2.35×。结论不是靠一个复制友好的数据集撑起来的。

![图3：十六类负载上的固定 action 与 SpecRouter](https://www.mulanai.com/fs/files/1206_8d055800_fig-work.jpg)

*图 3：空心点表示该负载最快固定 action，红色实点是 SpecRouter，横轴采用对数刻度。编辑负载中 SAM 很强，代码与聊天负载更常由 EAGLE-3 领先；SpecRouter 的红点大多位于对应空心点右侧。Qwen 的 CNN/DM 在显示精度下重合，GovReport 与 Alpaca 略低于固定 EAGLE-3。*

长上下文结果尤其值得看。Llama 上，固定 EAGLE-3 在 RepoBench、InfiniteBench、GovReport 分别只有 1.00×、0.89×、0.84×，后两者甚至不如不开投机。SpecRouter 分别达到 2.15×、1.19×、1.73×。它没有把 EAGLE-3 变强，而是在不合适的段落下不再固执地使用它。

### 接受长度真的会误导人

| 策略 | 每 block 提交 token | 每提交 token 耗时 |
|---|---:|---:|
| Draft LM | 5.03 | 24.8 ms |
| EAGLE-3 | 2.78 | 24.6 ms |
| SAM | 1.63 | 24.9 ms |
| **SpecRouter** | **3.73** | **15.6 ms** |

Draft LM 的提交长度最高，却没有更快；SpecRouter 的提交长度不是最高，单位 token 时间却比 EAGLE-3 少 37%。看到这里，论文题目里的 cost-aware 就不是包装词了，它确实改变了优化目标。

---

## 消融：最贵的一次「简化」，是把成本删掉

| 改动 | Llama 宏平均加速比 | 相对完整方法 |
|---|---:|---:|
| 完整 SpecRouter | 2.75 | — |
| 只选预测提交最长者，不看成本 | 2.31 | 降 16.0% |
| 用 SAM head 做 HVD-style 阈值 | 2.55 | 降 7.3% |
| 每条请求只路由一次 | 2.46 | 降 10.5% |
| 只用前缀统计 | 2.59 | 降 5.8% |
| 只用目标状态 | 2.69 | 降 2.2% |
| 静态 action 成本 | 2.75 | 降 0.1% |
| 去掉 workload intercept | 2.74 | 降 0.4% |
| 只保留回归损失 | 2.68 | 降 2.5% |
| 只保留决策损失 | 2.63 | 降 4.4% |
| 不做 causal refitting | 2.66 | 降 3.3% |
| 留一 workload 训练 | 2.59 | 降 5.8% |
| 加入 60/7/10 EAGLE-3 树 | 2.81 | 增 2.2% |

说实话，我最意外的是成本模型本身可以很简单。静态 action 成本已经几乎不差，去掉 workload 身份也只掉 0.4%。真正不能省的是**比较成本这个动作**，不是把成本函数学得多复杂。

目标状态也不是摆设。只用前缀统计时，N-gram 和 Draft LM 的 committed-token 占比都是 0；加入目标状态后，两者合计承担 15.8% 的 token，速度从 2.59× 提到 2.75×。只靠前缀特征，路由器学会的是「复制还是 EAGLE」；目标状态让它能识别更多局部机会。

![图5：目标状态与训练数据规模的影响](https://www.mulanai.com/fs/files/1206_b16a4abd_fig-repr.jpg)

*图 5：左图中，目标状态加统计在 640、2500、5000、10000 条训练请求下始终高于纯统计；后者在 2500 条后接近平台期，最终为 2.59×，完整模型为 2.75×。右图显示，纯统计只使用 SAM 与 EAGLE-3；完整模型的 token 构成为 N-gram 5.2%、SAM 34.5%、Draft LM 10.6%、EAGLE-3 49.7%。*

重复路由同样必要。只在请求开头选一次，速度掉到 2.46×，甚至低于事后 workload-best fixed 的 2.53×。四段真实轨迹能直观看到这种变化：编辑任务会频繁在复制和 Draft LM 间切换，MT-Bench 则几乎一直选择 EAGLE-3。

![图6：生成过程中 action 随文本变化](https://www.mulanai.com/fs/files/1206_d9a788f2_fig-swit.jpg)

*图 6：Delegate-52、RepoBench、GovReport、MT-Bench 四条 Llama 请求中，上排是局部事后参考，下排是 SpecRouter；横轴覆盖 256 个已提交输出 token，颜色表示 action。SpecRouter 并非简单复制事后策略，但能跟上文本段落的变化；MT-Bench 上两者都以 EAGLE-3 为主。*

留一 workload 训练也得到 2.59×，仍高于同分布下事后最佳固定项的 2.53×。不过结构化输出是弱项：BFCL 从 1.63× 降到 1.41×，Spider 从 2.10× 降到 1.97×。跨负载泛化存在，但不是免费的。

### 在线选择为什么反而慢

在同一五 action 执行器中，固定 EAGLE-3 为 2.16×，UCB 为 1.80×，EXP3 为 1.73×，SpecRouter 为 2.77×。请求级重置统计后，两个 bandit 近似均匀地探索 action，还给最贵但提交较长的 Draft LM 分配了最多 block。即使换用 throughput reward、保留跨请求统计，8 个变体中最好的也只有 Llama 1.84×、Qwen 1.67×，仍低于固定 EAGLE-3 的 2.03×、2.20×。

在 HedgeSpec 自己发布的 7 领域 EAGLE 专家池上，比较更有说服力：512 token 上限下，HedgeSpec 为 3.79×，SpecRouter 为 4.16×，且在 7 个领域全部领先。知道领域标签、直接调用匹配专家的策略为 4.26×；SpecRouter 不看领域标签，差距只有 2.2%。

| 专家池输出上限 | HedgeSpec | SpecRouter | 领域匹配专家，使用领域标签 |
|---|---:|---:|---:|
| 256 token | 3.68× | 4.14× | 4.22× |
| 512 token | 3.79× | 4.16× | 4.26× |

这里的区别不是「离线一定优于在线」，而是 SpecRouter 把完整的反事实监督提前摊销到训练期，并让当前目标状态参与每次选择；在线 bandit 的 arm 不含当前上下文，HedgeSpec 的全信息更新又需要在线评价所有 drafter。

---

## 跨 GPU 与 batch：复用的是 payoff，重新校准的是价格

部署实验固定同一个 Llama payoff checkpoint，在 A40、H200 与 batch size 1、4、16 的 6 种组合中测试。下面的 speedup 是 request-inclusive，与前面的 decode-only 主表不能直接混比。

| 部署 | 最佳固定项 | 重调阈值混合器 | SpecRouter，沿用 A40/B1 成本 | SpecRouter，重校准成本 |
|---|---:|---:|---:|---:|
| A40 / B1 | 1.83 | 2.07 | 2.34 | 2.34 |
| A40 / B4 | 1.27 | 1.46 | 1.62 | 1.63 |
| A40 / B16 | 1.00 | 1.01 | 1.04 | 1.08 |
| H200 / B1 | 2.15 | 2.40 | 2.53 | 2.52 |
| H200 / B4 | 1.58 | 1.75 | 1.87 | 1.91 |
| H200 / B16 | 1.00 | 1.01 | 1.04 | 1.08 |

在 B1、B4 以及跨到 H200 时，旧成本已经够用，重校准带来的变化最多 2.1%。到了 B16，固定 EAGLE-3 只剩 0.78× 或 0.81×，比不投机还慢；相对成本发生实质变化，重校准就开始值钱。

![图2：同一 payoff checkpoint 跨六种部署](https://www.mulanai.com/fs/files/1206_1ab63d5c_fig-tran.jpg)

*图 2：左图六种部署中，两种 SpecRouter 成本版本都快于固定项和重调阈值；B16 的柱从 1× 基线向上绘制。右图是 A40/B16 的 token 构成：沿用 B1 成本时仍有 78% token 经 EAGLE-3 提交；重校准后 83% 转向 SAM，接近局部事后参考的 75%，speedup 从 1.04× 升至 1.08×。*

这点很适合工程落地：文本分布没变，就不必重训预测器；机器、batch 或缓存行为变了，先重新报价。每个部署设置的成本校准使用 160 条训练请求，而不是再收一轮百万级标签。

### 延迟约束下，一个策略覆盖五档目标

只看平均 speedup 还不够，服务器关心的是 p90 TPOT 限制下能塞多少吞吐。作者在 A40 上用同步 batch、128 token 输出，对 503 条短上下文和 267 条长上下文请求测量 25、50、100 ms 三档限制。

8 个固定策略——target-only、N-gram、SAM 和 5 种 EAGLE-3 配置——每个都至少在一档限制下的所有已测 batch 上失败。SpecRouter 则满足实际可测的 5 个「上下文 × 延迟限制」组合，并在其中 3 个超过最快固定策略，另外 2 个差距在 3.5% 内，所有设置的 95% 区间都有重叠。

| 场景与 p90 TPOT | 最快固定策略吞吐 | SpecRouter 吞吐 | 相对结果 |
|---|---:|---:|---:|
| 短上下文，25 ms | 78.71，EAGLE-3 16/4/4，B2 | 82.61，B2 | 增 5.0% |
| 短上下文，50 ms | 143.01，EAGLE-3 16/4/4，B8 | 141.29，B8 | 降 1.2% |
| 短上下文，100 ms | 173.61，EAGLE-3 6/3/2，B24 | 167.53，B24 | 降 3.5% |
| 长上下文，50 ms | 20.09，SAM，B1 | 20.40，B1 | 增 1.5% |
| 长上下文，100 ms | 28.79，SAM，B4 | 29.03，B4 | 增 0.8% |

吞吐单位为 token/s，均含 prefill。这里不该宣传成全场景吞吐冠军；更准确的判断是，**一个路由策略覆盖了所有可达延迟档位，省去了按流量和 SLO 手工换配置。**

![图7：吞吐与 p90 TPOT 的折线](https://www.mulanai.com/fs/files/1206_043d0e06_fig-pare.jpg)

*图 7：短上下文与长上下文的横轴均为 p90 TPOT，纵轴为含 prefill 的请求吞吐；点是不同 batch，误差棒来自 3 次计时。黑色 SpecRouter 曲线贴着不同固定策略的上沿移动，而不是靠单一 batch 点取胜；长上下文没有策略达到 25 ms，因此正文只比较 50 与 100 ms。*

---

## 能否加新 drafter？可以，但不是零成本热插拔

新 action 需要满足两个条件：proposal 由已提交前缀和固定状态确定；即使它没参与之前的生成，也能追赶缓存到当前前缀，并把追赶时间计入成本。满足后，只需补标签、增加一个输出 head、校准成本，已有 head 可冻结。

- 加入 60/7/10 EAGLE-3 树：Llama 从 2.75× 到 2.81×，该树单独为 2.16×。
- 加入并行 drafter PARD：Llama 从同轮次的 2.76× 到 3.02×，PARD 单独为 2.40×；Qwen 从 2.93× 到 2.99×。
- 在 SGLang 的 Qwen3.5-9B 原生 MTP 池上：SpecRouter 端到端 2.02×，原生 MTP 单独 1.75×。
- 用 Token Recycling 替换 SAM：Llama 从 2.76× 降至 2.54×，Qwen 从 2.93× 降至 2.53×；与 SAM 并存也无额外收益。

结果很有分寸：路由器不是把任何差 action 都变成正收益，池子里有什么仍然重要。服务时屏蔽 N-gram 几乎不影响总速度，屏蔽 SAM 或 EAGLE-3 则分别把 Llama 降到 2.5636× 和 1.9534×。

---

## 我保留的几个疑问

**这不是一个跨目标模型通用的 predictor。** 同一个 Llama checkpoint 可以跨 A40/H200 和 batch 复用，但 Qwen3-32B、Llama-3.3-70B 都按相同配方重新训练了各自的 predictor。70B 实验还只覆盖 16 类中的 8 类、800 条测试请求。标题里的 reusable，更准确地说是「同一目标模型的 payoff 可跨部署复用」。

**离线监督精确，不代表收集便宜。** Llama 训练从 10,000 条请求构造了 1,648,541 条稠密反事实样本，约需 120 个 A40 GPU 小时。新增 4 个小型 EAGLE 配置时，2500 条请求的标注花 7.4 GPU 小时，训练新增 head 本身只需 11 秒。瓶颈显然在标签与 drafter 执行，不在这个小 MLP。

**局部最优不等于整段生成最优。** 每个 block 独立最小化 cost/token，会改变之后到达的决策点与缓存成本，论文也明确没有声称序列级最优。局部事后参考为 3.08×、3.31×，高于实际路由的 2.75×、2.95×；Llama 路由器与局部事后选择只在 66.8% block 上一致，不过 81.3% block 的实际 cost/token 已落在参考值 5% 内。剩余空间有多大、能否用序列规划拿到，现有结果还回答不了。

**baseline 也有边界。** HVD 当时没有公开实现，论文比较的是同一执行器里的 HVD-style 决策结构，不是原系统在 H100 上的复现；不同 campaign 的数字也不能拼接比较。好处是作者把这件事写明了，而且所有方法共享 action 实现，调参版与 HedgeSpec 原生专家池实验又补了两块短板。

**完整 action 池有显存税。** 常驻神经 drafter 约增加 3.3GB 权重，standalone Draft LM 的权重与 KV cache 还会压低最大 batch。一个实用解法是只保留 target-only、SAM、EAGLE-3 的 lean pool：最大 batch 与只用 EAGLE-3 完全相同，同时保留完整路由器 98.5%–99% 的速度；Llama 和 Qwen 分别达到 2.76× 与 2.92×。

此外，确定性标签依赖 proposal 与验证在不同后端可复现。实现变化若改变 action 的候选，就得重标该 action。跨请求 suffix cache、continuous batching 下每请求独立 action，以及带自身历史状态的自适应 drafter，都还没有被主系统完整解决。

---

## 我的判断：不是新 Drafter，而是一层值得留下的控制面

我觉得 SpecRouter 的贡献不在 0.58M 网络结构，那只是一个普通 MLP；也不在提出了新的投机采样算法。它把三件已有思想接得很顺：无损验证带来的反事实标签、目标隐藏状态提供的局部文本信息、predict-then-optimize 的成本决策。真正的新意是这套接口让不同 drafter 家族能在同一个可训练、可计价的框架里协作。

如果你正在做推理引擎，我会优先带走三条经验：

1. **别再只报 acceptance length。** 同时记录 proposal、verification、cache catch-up 与路由耗时，优化每提交 token 的墙钟时间。
2. **把 payoff 与 cost 分库管理。** 文本侧模型稳定训练，部署侧成本按 GPU、batch、上下文桶重新校准；先尝试静态或线性成本，不要一上来做复杂控制器。
3. **先建 lean pool，再考虑扩容。** Target-only + SAM + EAGLE-3 已拿到大部分收益，还不会额外压缩 EAGLE-3 的 KV 容量。新 drafter 是否值得加入，要看它带来的标签、显存与维护成本，而不是只看离线接受率。

所以，这篇论文值得细读吗？做投机解码、在线服务或多 drafter 系统的人，值得。它没有解决所有调度问题，却把「每个位置该让谁起草」从手工阈值和线上试错，推进到了一个证据很扎实的监督学习方案。这个方向未必只有一种实现，但**成本与收益分治**很可能会成为后续系统设计反复采用的原则。

## 参考资料

- SpecRouter 原文：https://arxiv.org/abs/2612.00644
- EAGLE-3：https://arxiv.org/abs/2503.01840
- SAM Decoding：https://arxiv.org/abs/2411.10666
- SuffixDecoding：https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7aea253ab34a773967f1e4cdea9e4fb-Abstract-Conference.html
- HedgeSpec / Not-a-Bandit：https://arxiv.org/abs/2510.20064
- HVD：https://arxiv.org/abs/2606.01019

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
