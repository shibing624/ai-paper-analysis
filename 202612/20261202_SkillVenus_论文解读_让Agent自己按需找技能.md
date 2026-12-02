# 技能库一年涨了 2375 倍，Agent 却还只在开场搜一次

你有没有碰到过这种场景：给 Agent 派一个"把这份数据清洗完再出一份分析报告"的活儿，系统在开头根据这句话捞了三个技能塞进上下文，然后就再也不管了。跑到一半，Agent 撞上一个没见过的 Parquet 分区写法，卡在那儿反复试错——那个能救它的技能，其实就躺在库里，只是没人在那一刻去找。

我之前调这类技能路由的时候就觉得别扭：检索器拿到的是用户那句笼统的任务描述，可真正难住 Agent 的，往往是执行到第三步才冒出来的一个具体卡点。这两者根本不是同一种查询。

上周翻到 Skill-Venus（arXiv:2611.38132），读完之后有点被说服，也有几处想皱眉。

---

**核心摘要**：技能库正在爆炸式膨胀（SkillsMP 一年从 1,727 涨到 410 万+），而主流技能检索仍停留在"拿用户原始任务做一次查询"的静态匹配上。Skill-Venus 把技能检索打包成一个 meta-skill，让 Agent 在执行中自己判断何时搜、搜什么、加载哪个、需求变了再搜一次；为了训练这套检索器，作者造了一条以技能为锚的合成流水线，产出近 10 万个可执行任务、约 39.2 万条执行轨迹，从中挖出 14.6 万条查询和 15.6 万个正例对，用带掩码的对比目标微调 Qwen3-Embedding。三个 Agent 模型上，端到端任务平均得分相对涨 6.3%，技能搜索调用次数平均降 26.4%。这不是底层架构突破，是一次把"数据—监督—评测"三件事一起补齐的工程整合，值得细读的是它的监督信号设计，而不是那个 0.6B 的检索模型。

---

## 📖 论文信息

| 项目 | 内容 |
|---|---|
| 标题 | Skill-Venus: Towards Agent-Oriented Skill Search |
| arXiv | [2611.38132](https://arxiv.org/abs/2611.38132)（cs.CL，2026-11-27 提交） |
| 团队 | Venus Team，Ant Group |
| 作者 | Sunhao Dai、Changle Qu、Minghao Tang、Xiaofeng Wu、Jingwen Chen、Shiyu Ni、Qiao Tong、Guoqing Wang、Changshuo Zhang、Keping Bi、Changhua Meng、Weiqiang Wang（按 arXiv 摘要页顺序，另列 Venus Team 署名） |
| 代码与数据 | [github.com/inclusionAI/Skill-Venus](https://github.com/inclusionAI/Skill-Venus) · [HuggingFace collection](https://huggingface.co/collections/inclusionAI/skill-venus) |

核心贡献者是 Sunhao Dai、Changle Qu、Minghao Tang、Xiaofeng Wu，通讯作者 Sunhao Dai 与 Changhua Meng。作者列表按姓氏字母序排列，这点论文里专门说明了。

---

## 🎯 一、这个痛点，是不是被夸大了？

先看一张图。

![图1：Skill-Venus 的动机与结果总览](https://arxiv.org/html/2611.38132v1/Skill-Venus-abstract_v5.png)

*图1：论文的"一图流"。(a)(b) 对比用户导向与 Agent 导向的技能检索；(c) 不同基座规模下 Recall@5 的提升，0.6B 涨 9.94 个点、4B 涨 12.61 个点、8B 涨 13.27 个点；(d) 三个 Agent 的平均任务得分与平均搜索调用次数变化。*

![图2：技能库增长与两种检索范式](https://arxiv.org/html/2611.38132v1/Skill_Search_intro_5.png)

*图2：(a) SkillsMP 收录技能从 2025 年 11 月的 1.7K+ 涨到 2026 年 11 月的 4.1M+，约 2375 倍；(b) 用户导向检索在任务开始时用完整任务描述查一次，加载初始技能集后执行；(c) Agent 导向检索把搜索做成 meta-skill，在执行中形成子查询、检索、加载、应用并观察，出现新需求再发起下一轮。图底部三行对比很关键：查询从 user tasks 变成 agent queries，目标从 query–skill relevance 变成 task utility，集成方式从 custom router 变成一个 meta-skill。*

说实话，我第一反应是"4.1M 这个数有多少水分"。一个开放索引站一年灌进 410 万条，重复、空壳、过期 SOP 恐怕占了一大半。论文自己也做了去重合并，最终统一语料库是 **965K** 个技能——从 410 万到 96.5 万，这一步就让"规模爆炸"的叙事冷静不少。但即便按 96.5 万算，全部塞进上下文也是不可能的，检索依然是刚需。

这里得把两件事拆开，很多讨论混在一起了。Claude Code、Codex 这类系统用的 **progressive disclosure**（渐进式披露）解决的是"加载成本"：启动时只把技能的 name 和 description 放进上下文，命中了再读完整 SKILL.md，需要时再读 references/ 或跑 scripts/。Anthropic 在 2025 年 10 月提出 Agent Skills，同年 12 月开放成跨平台标准；后来 Skills over MCP 那套升级里，官方给的说法是按需加载工具定义能省下 85% 以上的上下文占用。

这套机制的前提是——**你得先知道有哪些技能可选**。它管的是"已安装技能怎么用得省"，管不了"从 96.5 万的外部库里找到那个对的"。Skill-Venus 切入的正是后面这个洞。

再看第二个更实在的问题：一次检索够不够？

复杂任务是分阶段的。用户说"分析数据并写报告"，Agent 真正会卡住的地方是"怎么用 profiling 定位 Python API 的内存泄漏"、"怎么给 PostgreSQL migration 做锁与回滚安全检查"。这些需求在原始指令里根本不存在，是跟工具交互、看到中间结果、撞上报错之后才浮出来的。反过来，开头看着跟任务很配的技能，可能到了具体操作那一步完全用不上。

两种范式的差别，摆一张表更清楚：

| 维度 | 用户导向（User-Oriented） | Agent 导向（Agent-Oriented） |
|---|---|---|
| 查询来源 | 完整的用户任务指令 | 当前执行状态下的中间能力需求 |
| 检索时机 | 任务开始前一次 | 执行中按需、可多轮 |
| 优化目标 | 查询与技能的语义相关性 | 技能对任务推进的实际效用 |
| 集成方式 | 外部路由模块 / 定制检索器 | 一个可复用的 meta-skill |
| 需求变化时 | 无法响应 | 重新组织查询再次检索 |
| 论文里的例子 | SkillRouter、SkillRet、R3 | Skill-Venus |

所以痛点不算伪命题。但要说清楚：它成立的前提是任务足够长、阶段之间能力需求会漂移。论文后面在 SkillsBench 上的结果恰好印证了这点——那个 benchmark 里约 80% 的轨迹只有一次搜索，检索器几乎没机会影响结果，各模型分数差异很小、跑次之间波动还大。作者干脆把它从主实验里剔除了，只在附录 C 报告。这个处理我觉得挺诚实，也反过来划出了方法的适用边界：**短任务、一步到位的事，这套东西意义有限**。

---

## 🧠 二、核心 idea：把"找技能"本身做成一个技能

一句话讲完：不写外挂路由，把检索能力封装成一份 `SKILL.md`，让 Agent 自己决定什么时候搜、搜什么、加载哪个。

这个转换比我预想的更讨巧。它把"要不要检索"从系统层的硬编码逻辑，变成了 Agent 的一次推理决策。用户照常提交任务，技能发现变成执行过程的一部分。

论文把可执行任务写成 $\xi=(x, I, E, V)$：$x$ 是用户指令，$I$ 是初始输入，$E$ 是执行环境，$V$ 是任务验证器（checker）。技能库记作 $\mathcal{S}$。在第 $t$ 轮，Agent 基于已有轨迹 $h_{t-1}$ 生成推理 $r_t$ 和动作 $a_t$；当它决定 $\textsc{Search}(q_t)$ 时，检索器 $R_\theta$ 对 $\mathcal{S}$ 排序返回 top-K：

$$\mathcal{C}_{t}=R_{\theta}(q_{t};\mathcal{S})=(s_{t,1},\ldots,s_{t,K})$$

Agent 看候选的名字和描述，挑一个调 `Fetch` 拿完整指令和配套资源，接着干活；后续观察里冒出新需求，就再来一轮。执行结束产出 $y$，验证器给分 $V(y)$。

附录 E 把这份 meta-skill 的 `SKILL.md` 全文放出来了，我读到几处挺有意思的细节：

```bash
# 只返回候选的 name / description / skill_id，不加载正文
skill-search search --query "diagnose Python API memory leak with profiling" --top-k 5

# 用精确的 skill_id 取回完整 SKILL.md 与附件
skill-search fetch --skill-id "<skill_id>"
```

配套的规矩写得很像人话：查询要**短、单一意图**，别复制整个任务 prompt；独立的需求拆成不同查询，紧耦合的操作合成一条；明确写了 `Avoid oversearching`，"多数任务尽量控制在 5 次搜索以内，找到了能用的就停"。三条 when-to-search 依次是：已有指引能覆盖就复用、不需要专门指引的简单活儿直接干、可能有收益的实质工作开始前先搜一次。

等等，这里有个东西得记下来——**搜索预算是写在 meta-skill 提示词里的**。后面看到"搜索调用降 26.4%"这个数，得回来想想归因。

顺着这个范式往下，作者点了两个绕不开的难点。一是检索模型得读懂 agent query：那是"配置某个工具""诊断某个报错"这类片段式需求，不是完整任务描述，语义分布完全不同。二是光靠相关性不够，得看**效用**（utility）：一个技能话题上很贴，但给的流程跟当前环境不兼容、或者压根推不动任务，那它就是废的。作者引的是 utility-centric retrieval 那条线（Uplift-RAG、SIGIR 2026 的 "Beyond relevance"），思路是把检索目标从"像不像"挪到"有没有用"。

这两个难点，直接决定了后面整条数据流水线长什么样。

---

## 🏗️ 三、近 10 万个能跑的任务，是怎么造出来的

想训练这种检索器，得有两样数据：Agent 执行中真实发出的查询，以及"这个技能到底帮上忙没有"的标签。现有的大规模技能检索数据集（SkillRet 那类）只标注了完整任务与技能的语义相关性，既没有执行环境，也没有验证器，压根无法评估效用；而带可执行任务的 benchmark（SkillsBench 87 个、SkillEval-v1 100 个）又太少，是给评测用的，不是给训练用的。

于是作者自己造。

![图3：以技能为锚的数据合成流水线](https://arxiv.org/html/2611.38132v1/skill_synthesis_pipeline_v4.png)

*图3：五个阶段。(a) Skill Configuration：单个技能直接入库，2–5 个技能的组合走聚簇采样，由 Jev（StartLux-Decision-v1-35B-A3B 实例化）审核连贯性、成员贡献与信息充分度。(b) Task Construction：GLM-5.3-Flash 分别扮演任务生成器、验证器构造者、审核者；能客观判定的配 Python checker，需要语义判定的配冻结 rubric；任务与验证器一起 hash 冻结成不可变契约，私有解题过程不进公开指令以防泄漏。(c) Task Validation：用 2–5 个带实质错误的输出做负对照校验验证器，三个模型当参考 Agent 试解并做 grounding audit。(d) Utility Filtering：同一冻结任务在 none / oracle 两种条件下独立跑，比较得分差。(e) Task Packaging：打包公开指令、起始输入、源技能包、私有评测规格与 provenance。*

语料库这头，从在线技能集合和代码仓库收集，跨源合并重复记录、剔除缺关键信息的条目、保留溯源，得到 $\mathcal{S}$ 共 **965K** 个技能。它同时是检索空间和造任务的能力来源。

五步里最值得聊的是 (d) Utility Filtering 这一环。任务可解不等于对技能检索有用——Agent 不看技能也能做出来，那这题就是白造的。作者用 Harbor + OpenCode 当执行框架，对同一个冻结任务在 matched 条件下各跑一遍：`none` 完全不给技能，`oracle` 把全部源技能 $A$ 挂载可用。两次都是全新会话、相同工具、相同执行预算，都拿不到参考答案和私有评测材料。效用增益定义为：

$$\Delta_{\pi}(\xi,A)=\overline{V}_{\pi,\mathrm{oracle}}(\xi,A)-\overline{V}_{\pi,\mathrm{none}}(\xi)$$

只要有一组配对比较出现正的 $\Delta_\pi$ 就留下；rubric 判分的还要求每个裁判都给出正向收益且完成判定一致。多技能任务里，$\Delta_\pi$ 量的是整组技能的效用，不是单个成员的贡献（这块后面靠 leave-one-out 补）。

这个"配对执行 + 差分筛选"的设计我觉得是全篇最扎实的一处。它把"这个任务需要技能"从一句主观判断，变成了一个可复现的测量结果。代价也明摆着：每个候选任务要跑两遍完整 Agent，算力消耗不小，所以作者把前面的参考试解用轻量原生循环做，只有过了验证器校验、有 source-grounded 参考解的任务才进这一步。

最终数字链条是这样的：

| 环节 | 规模 |
|---|---|
| 统一技能语料库 | 965K 个技能 |
| 合成并冻结的可执行任务 | 近 100,000 个 |
| 进入效用标注的执行轨迹 | 约 392,000 条 |
| 挖出的查询 | 约 146K 条 |
| 正例 query–skill 对 | 156K 个 |
| SkillBench-Venus-E | 250 个任务（226 单技能 + 24 多技能，289 个不同源技能包） |
| SkillBench-Venus-S | 1,000 条查询，来自 352 个任务，3,785 个正例对 |

轨迹采集用了四个模型（Qwen3.8-27B、Qwen3.8-Flash-Next、GLM-5.3-Flash、DeepSeek-V4.1-Flash）配两个检索器（BM25、Qwen3-Embedding-0.6B）。用两种检索器混采，是为了让查询分布别被单一检索器的偏好带偏——这个小心思值得记一下。

---

## 🔧 四、监督信号：不看最终得分，看"这一步有没有推进"

有了轨迹，怎么标正例？

![图4：从 Agent 轨迹中挖掘效用信号](https://arxiv.org/html/2611.38132v1/utility_signal_mining.png)

*图4：上方是带技能搜索的 Agent 轨迹，从一次 Fetch 里抽出三样东西——原始查询 $q_i$、技能内容 $s_i$、读完技能之后的局部执行窗口 $w_i$；下方是一个 rubric judge，把任务上下文、查询、技能内容、执行窗口一起吃掉，单次调用里判三件事：(1) Query–Skill Relevance 内容是否契合当前搜索需求；(2) Skill Adoption 后续动作里是否真的用上了技能里的方法；(3) Task Progress 用了之后是否出现可见推进。左侧先做 Query–Skill Filter 清掉明显无效查询和错配技能，右侧输出有用的正例 $(q_i, s_i^+)$。*

做法挺朴素：把每次 `Fetch` 的技能 $s_i$ 回溯匹配到触发它的查询 $q_i$，再截取技能内容返回之后的**局部执行窗口** $w_i$——最多 10 个 Agent 步，遇到下一次搜索或轨迹结束就停。任务指令、查询、技能内容、这个窗口一起塞给 rubric judge。

三条判据的门槛设得不一样，这是我觉得精巧的地方：

- **相关性**：技能提供了适用于当前需求的知识或流程，覆盖一部分需求也算。
- **采纳**：目标技能的内容与后续动作要有具体对应，比如真去应用了某条规则、命令或方法。光"读了技能"或者"表示打算用"不算数。
- **任务推进**：应用之后要看得见进展，比如解决了一个报错、通过了一项检查、产出了要求的产物。

关键在于一句：**这个判定只看局部后果，不要求任务最终完成，也不查最终 task reward**。

说实话看到这儿我停了一下。传统的做法要么拿最终成败当标签（信号太稀疏，长任务里几十步才有一个 reward），要么拿语义相似度当标签（跟"有没有用"脱节）。这里取的是中间尺度：一个 10 步窗口里的"用了，而且推动了"。它不完美——局部推进未必导向最终成功——但对训练检索器来说，这个粒度刚好能把"检索—加载—应用—见效"这条因果链闭合起来。这个取舍我是真觉得漂亮。

坦率讲，我不太确定的地方也在这儿：rubric judge 本身是 LLM，三条判据尤其是"采纳"和"推进"都需要读执行轨迹做推断，噪声不会小。论文没给出人工抽检的一致率，只说了过滤掉明显无效查询和错配技能。整条流水线从任务生成、验证器构造、可解性判定、grounding audit 到效用标注，几乎每一环都压在 LLM 裁判上（GLM-5.3-Flash、Qwen3.8-Flash-Next、Qwen3.8-Max、GPT-6 Astra、DeepSeek-V4-Flash），还用 Qwen3-Embedding-0.6B 参与挖硬负例。这种自举式的数据生产，误差会不会沿着链路累积，我没看到量化分析。可能作者觉得规模够大能摊薄，但缺一组人工校验数字，总觉得少了块拼图。

---

## 📐 五、训练：一个把已知正例 mask 掉的 InfoNCE

基座模型是 Qwen3-Embedding-0.6B。训练数据两路 1:1 混合，且每个 batch 只装单一来源：一路是上面挖出的 agent queries，另一路是 SkillRet 公开的 63,259 条完整任务查询训练集（好让模型别丢掉处理原始用户请求的能力）。agent query 每个样本配 1 个正例 + 7 个硬负例（BM25 和 Qwen3-Embedding-0.6B 一起挖）+ in-batch negatives；SkillRet 那路只用 in-batch negatives。

训练配置：AdamW，batch size 256，weight decay 0.01，学习率预热到 $2\times10^{-5}$ 再用线性衰减，训 1 个 epoch。

然后是那个 masked InfoNCE。要理解它为什么存在，得先说 in-batch negatives 的老毛病：这个技巧从 DPR 时代就是标配，一个 batch 里其他样本的正例统统当本 query 的负例，白拿 B-1 个负例，batch 越大负例越难越好。但 batch 一大，假负例（false negative）就冒出来了——别的样本的正例，其实跟当前 query 也相关，标准 InfoNCE 会把它往远处推，等于给模型灌了互相矛盾的梯度。

这不是新鲜问题。RocketQA 用 cross-encoder 去噪、Compass-Embedding v4 搞 Class-Aware Masking、ACL 2026 一篇用 hash 比对掩码掉重复文档，都是同一条思路的不同变体。SkillBench 这里的具体触发点是 SkillRet：63,259 条查询却只有 10,123 个技能，多条查询共享同一个正例技能，撞进同一个 batch 的概率相当高。

作者的改法很轻：对查询 $q_i$，记已知正例集合 $\mathcal{P}_i=\{s_{i,1}^{+},\ldots,s_{i,m_i}^{+}\}$，训练 $(q_i, s_i^{+})$ 时把 $\mathcal{P}_i$ 整个从负例池 $\mathcal{N}_i$ 里剔掉。$z_i(s)$ 是温度缩放后的余弦相似度：

$$\mathcal{L}=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(z_{i}(s_{i}^{+}))}{\exp(z_{i}(s_{i}^{+}))+\sum_{s\in\mathcal{N}_{i}\setminus\mathcal{P}_{i}}\exp(z_{i}(s))}$$

就一个集合减法 $\mathcal{N}_{i}\setminus\mathcal{P}_{i}$，没有额外模型、没有额外算力。检索指令也统一成一句 "Given a search query, retrieve skills that provide the knowledge or procedures needed to address it"，训练两路、评测所有 benchmark 都用同一条，BM25 则用原始查询不加前缀。

这个改动别当成理论创新，它是一次对症下药的工程选择。但 5.4 节的数据确实支持它有用：训练查询数从 10k 加到 146k 时，SkillBench-Venus-S 的 Hit@3 从 46.90 爬到 51.50，SkillRet 的 R@5 从 81.74 到 85.04；而且只喂 10k 查询的模型就已经超过 Qwen3-Embedding-8B、逼近 R3-Embedding-0.6B。作者的解释是两条：agent queries 提供了有用的监督，正例掩码减少了冲突信号、稳住了训练。我倾向认为第二条占的比重不小——它恰好解释了为什么在 SkillRet 这种"多查询共享正例"的数据上也能涨。

---

## 🧪 六、两个 benchmark 怎么造的，以及为什么非造不可

端到端分数混了检索质量和 Agent 用技能的能力两件事，而且每换一个检索模型就得把 Agent 重跑一遍，贵。所以作者拆成两个互补的评测集。

![图6：SkillBench-Venus-E 的构建](https://arxiv.org/html/2611.38132v1/VenusBench-E2E-Construction_v2.png)

*图6：(a) Task Curation：单技能任务按 none/oracle 配对筛选，求解器的 oracle 得分不低于 0.8 且比 none 高出至少 0.2 才算合格，再按"恰好 1 个 / 恰好 2 个 / 全部 3 个求解器合格"分层；多技能任务用 leave-one-out，要求完整技能集既优于无技能、也优于去掉任意一个成员。(b) Verifier Refinement：GPT-6 Astra 做 Review → Repair → Validate，checker 要拿正确解、等价实现、部分正确/错误输出、畸形或缺失产物逐一测过，系统错误单独记账。(c) 冻结 250 个验证任务，在 none / oracle / meta-skill 三种条件下用同一个可执行 checker 做配对评测，明确标了 "No judge model"。*

造 E 版的核心动机，是作者嫌现有 benchmark 的"有技能 vs 没技能"差距太小，分不出是不是真用了技能。于是干脆按测出来的技能效用挑任务。结果就是 Table 1 那个有点夸张的 gap：

| 模型 | None 部分得分 | Oracle 部分得分 | Δ（pp） | Oracle 完全完成 | 技能使用率 |
|---|---|---|---|---|---|
| Qwen3.5-4B | 11.81 | 34.87 | +23.06 | 22.93 | 57.73 |
| Qwen3.8-Max | 37.06 | 83.32 | +46.26 | 71.07 | 98.53 |
| DeepSeek-V4.1-Flash-1017 | 43.57 | 85.61 | +42.04 | 72.67 | 97.07 |
| **11 个模型均值** | **29.89** | **72.44** | +42.55 | **58.97** | **87.37** |

*表1（节选）：SkillBench-Venus-E 上的技能访问敏感性，每题跑 3 次取平均。部分得分从 29.89 涨到 72.44，完全完成从 13.87 涨到 58.97。*

我的第一反应是：这个 gap 是**设计出来的**，不是发现出来的。任务经过了 utility filtering，等于把"有技能就能涨分"的样本专门挑出来组成评测集。用它来验证 benchmark 的区分度没问题，但拿它当"技能有多重要"的证据就不太站得住。后面读到主实验涨幅时，这个筛选偏差得一直放在脑子里。

好在作者自己也留了个诚实的观察：即便 7 个模型技能使用率超过 95%，完全完成率也只在 68.53%～72.67% 之间。**拿得到技能，不等于用得好技能**。这句话其实点出了整个领域更难的那一半。

![图7：SkillBench-Venus-S 的构建](https://arxiv.org/html/2611.38132v1/SkillBench-Venus-S-Construction.png)

*图7：(a) 从 SkillEval-v1、SkillsBench、SkillBench-Venus-E 上跑四个 Agent 收集轨迹，抽出执行中发出的查询，用 Qwen3.8-Flash-Next 过滤无效查询、把同一需求的不同措辞归组，每组留一条原始措辞做代表查询。(b) 沿用 TREC 式的 pooling：在约 965k 技能库上，用 BM25、Qwen3-Embedding、SkillRouter、SkillRet、R3 五个检索器各取 Top-20，合并去重。(c) Qwen3.8-Flash-Next 判 query–skill 相关性，Qwen3.8-Max 二次复核正例标签是否有技能内容支撑。最终 1,000 条查询、3,785 个正例对。*

S 版是离线检索评测，便宜，可以先拿来筛模型再跑端到端。5.3 节的实验也确实验证了它跟下游表现趋势一致，这个 proxy 是成立的。

把它跟已有 benchmark 摆一起，差别一眼就出来：

| Benchmark | 评测方式 | 技能访问 | 查询类型 | 测试集 | 语料规模 |
|---|---|---|---|---|---|
| SkillsBench | 端到端 | 任务专属技能 | — | 87 任务 | — |
| SkillEval-v1 | 端到端 | 任务专属技能 | — | 100 任务 | — |
| SkillRet | 离线检索 | 检索在执行前 | 任务请求 | 4,392 查询 | 6,006 |
| R3-Skill | 离线检索 | 检索在执行前 | 任务请求 | 5,696 查询 | 2,050 |
| SkillBench-Venus-E | 端到端 | 按需检索 | Agent 查询 | 250 任务 | 965k |
| SkillBench-Venus-S | 离线检索 | 按需检索 | Agent 查询 | 1,000 查询 | 965k |

*表8（精简）：只有 Venus 这两个是按"执行中按需检索 + Agent 查询"来设计的，语料规模也拉到了 965k 量级。*

---

## 📊 七、实验结果：数据说话，也带点怀疑

主实验对比了 BM25、Qwen3-Embedding 三个规模（0.6B / 4B / 8B），以及四个技能专用检索模型（SkillRouter、SkillRep、SkillRet、R3，都是 0.6B）。评测指标是 Hit@k、Recall@k、NDCG@k。端到端用 Qwen3.8-27B、GLM-5.3-Flash、DeepSeek-V4.1-Flash-1017 三个 Agent，前两个算 in-domain，第三个算 out-of-domain，统一 OpenCode harness、关掉联网、temperature 1.0、top-p 0.95、每题 1,800 秒预算、独立跑 3 次取平均。

### 离线检索：BM25 反常地能打

| 检索模型 | H@1 | H@3 | H@5 | R@5 | N@5 |
|---|---|---|---|---|---|
| BM25 | 38.10 | 47.10 | 50.90 | 29.45 | 34.98 |
| Qwen3-Embedding-0.6B | 29.80 | 39.50 | 44.20 | 23.11 | 27.48 |
| Qwen3-Embedding-4B | 29.30 | 39.40 | 44.80 | 23.37 | 27.40 |
| Qwen3-Embedding-8B | 30.00 | 41.00 | 46.40 | 24.47 | 28.55 |
| SkillRouter-Embedding-0.6B | 22.60 | 31.30 | 34.90 | 16.63 | 20.36 |
| SkillRep-Embedding-0.6B | 28.30 | 37.60 | 42.10 | 21.95 | 26.18 |
| SkillRet-Embedding-0.6B | 30.90 | 41.00 | 45.00 | 24.49 | 28.76 |
| R3-Embedding-0.6B | 30.40 | 39.40 | 45.00 | 23.84 | 27.97 |
| **Skill-Venus-Embedding-0.6B** | **42.00** | **51.50** | **55.90** | **33.05** | **38.50** |

*表2：SkillBench-Venus-S，查询来自 Agent 执行过程。*

看这张表我有点想笑：**BM25 把除 Skill-Venus 外的所有 dense baseline 全赢了**，H@1 38.10，比 Qwen3-Embedding-8B 的 30.00 高出 8 个点，四个专门训过的技能检索模型更是集体落后于通用 embedding。作者的解释合理——Agent 表达即时需求时爱用短、关键词式的查询，天然利好词法匹配；而那些专用模型的训练查询都是完整任务描述，分布对不上。

这个结果其实比"Skill-Venus 拿了第一"更有信息量。它说明 **agent query 是一个独立的检索域**，拿任务级数据训出来的模型在这儿会塌。Skill-Venus 相对自己的基座 Qwen3-Embedding-0.6B，H@1 从 29.80 到 42.00，涨了 12.2 个点，R@5 从 23.11 到 33.05，涨 9.94 个点。

### 完整任务请求：涨，但不是全胜

| 检索模型 | H@5 | R@5 | R@10 | N@5 | N@10 |
|---|---|---|---|---|---|
| BM25 | 48.70 | 35.96 | 41.84 | 32.53 | 34.65 |
| SkillRouter-Embedding-0.6B | 88.87 | 71.65 | 76.45 | 69.51 | 71.37 |
| SkillRet-Embedding-0.6B | 91.69 | 80.38 | 85.89 | 76.98 | 79.15 |
| R3-Embedding-0.6B | 94.19 | 83.43 | 88.43 | 80.38 | 82.34 |
| **Skill-Venus-Embedding-0.6B** | **93.53** | **85.04** | **90.05** | **80.89** | **82.85** |

*表3（节选）：SkillRet，4,392 条完整用户请求、6,006 个技能的官方语料。*

排名整个翻了个个儿：BM25 落后一大截，稠密模型占优。Skill-Venus 在 R@5、R@10、N@5、N@10 四项领先，但 H@5 的 93.53 输给 R3 的 94.19。论文原文写的是 "leading on four of the five metrics"，没含糊过去，这点我给个好评。

一个 0.6B 模型，混合了 agent 查询训练之后，在别人的主场也没掉队，这个泛化表现算稳。

### 端到端：那两个宣传数字怎么来的

| Agent | w/o Skill | w/ Gold Skills | Qwen3-Emb-0.6B | Skill-Venus-0.6B | BM25 |
|---|---|---|---|---|---|
| Qwen3.8-27B | 50.75 | 82.02 | 67.97 | **72.54** | 71.08 |
| GLM-5.3-Flash | 47.29 | 79.12 | 67.54 | **71.62** | 69.93 |
| DeepSeek-V4.1-Flash-1017 | 56.43 | 82.88 | 75.24 | **79.79** | 78.02 |

*表4（Avg. Score 列，节选）：SkillBench-Venus-E 与 SkillEval-v1 两个 benchmark 得分的均值。w/ Gold Skills 是预装标准答案技能的上界参考。*

平均得分 67.97 → 72.54（+6.7%）、67.54 → 71.62（+6.0%）、75.24 → 79.79（+6.0%），三个相对涨幅取平均约 6.3%。注意是相对百分比，不是 6.3 个百分点。

搜索调用那 26.4% 更能拆。Figure 1(d) 给的是两个 benchmark 上 `# Search Calls` 的均值（可以跟 Table 4 对上：Qwen3.8-27B 用 Qwen3-Emb 是 (7.22+11.92)/2 = 9.57，换 Skill-Venus 是 (3.39+8.91)/2 = 6.15）：

| Agent | Qwen3-Emb 平均搜索次数 | Skill-Venus 平均搜索次数 | 相对降幅 |
|---|---|---|---|
| Qwen3.8-27B | 9.57 | 6.15 | 35.7% |
| GLM-5.3-Flash | 5.32 | 3.80 | 28.6% |
| DeepSeek-V4.1-Flash | 26.64 | 22.66 | 14.9% |

三者相对降幅的算术平均 (35.7+28.6+14.9)/3，正好 26.4%。所以这个数是"三个模型各自降幅的平均"，不是全局调用总量的降幅——三个模型的差异其实很大，从 14.9% 到 35.7%。DeepSeek 那个 Agent 本身搜索调用就多（平均 26.64 次），降得也最少。看到这个分布，我对"少搜 26.4%"这句话的感受会保守一些。

还有个归因问题得说清楚：所有对比组用的是**同一份 meta-skill**，那份 `SKILL.md` 里明写着"多数任务控制在 5 次搜索内、找到能用的就停"。所以对比是公平的，调用数下降不是提示词硬压出来的，而是检索更准 → 更早命中可用技能 → Agent 更早判断"不用再改查询了"。机制上说得通。但换个角度看，这条曲线的天花板也被这个提示词约束住了：如果检索器再准一点，能省的次数未必线性往下走。

另外 Table 4 里 BM25 平均得分（71.08 / 69.93 / 78.02）又赢了其他所有 dense baseline，跟离线结果一致。一个纯词法基线在两个 benchmark 上压过一堆专用模型，这个 baseline 选得挺"巧妙"的——它既让论文显得诚实，也让"我们训了个专用检索器"这件事的必要性打了个问号。

### 规模、语料与企业场景

| 检索模型规模 | H@1 | H@3 | R@5 | E2E 得分 | 搜索次数 |
|---|---|---|---|---|---|
| 0.6B | 42.00 | 51.50 | 33.05 | 71.54 | 3.39 |
| 4B | 44.70 | 54.80 | 35.98 | 72.92 | 3.60 |
| 8B | 46.10 | 56.30 | 37.74 | 74.02 | 2.90 |

*表5：同一份训练数据放大基座模型，离线检索和端到端都单调往上走，说明数据和方法能吃到模型规模的红利。Figure 1(c) 里 8B 相对基座的 R@5 增益是最大的 13.27 个点。*

Figure 8 是数据量曲线：10k → 146k 条训练查询，SkillBench-Venus-S 的 Hit@3 从 46.90 爬到 51.50，SkillRet 的 R@5 从 81.74 到 85.04，趋势干净。Figure 9 是语料规模：在 50k / 100k / 500k / 965k 四个库上，三家检索器的性能都随库变大往下掉，端到端分数大体跟着掉，Skill-Venus 在四档上都保持领先。这条曲线其实比"涨了几个点"更贴近真实部署——库只会越来越大。

企业场景那组数据（Table 6）来自论文提到的 Ant ToolCenter 内部技能平台的用户搜索日志，是个完全 OOD 的集合。相对平台原有检索服务，Hit@5 +12.74%、MRR@5 +5.36%、NDCG@5 +15.57%。全部用内部技能、真实用户查询，没在训练里见过，这个泛化结果我觉得比自建 benchmark 上的分数更有说服力。

附录 C 还报了 SkillsBench 上的结果：因为约 80% 轨迹只搜一次，各模型得分差异很小、跑次波动大，主实验剔除了它；但 Skill-Venus 在两个 Agent 上的 Hit@3（38.90 / 27.52）和 Recall（30.71 / 28.70）仍然都是最高的。检索优势在，只是没机会转化成任务分数。这个"负结果"我读着反而放心。

---

## 🤔 八、我的判断：亮点、水分和没解决的问题

把包装剥掉，这篇论文真正的贡献就三块。

**一是范式改成 agent-native**。 把检索做成 meta-skill，让 Agent 自己发起查询、按需加载、需求变了再搜。不过"动态检索"这个方向不算它独一份——论文 6.1 节自己就点了 SkillBrowser（arXiv:2610.23554）和 JitSkill / Just-in-time skill retrieval（arXiv:2611.01701）是 concurrent work。所以看到"我们提出新范式"别太当真，差异点在 **agent-native**：查询和监督信号都是从 Agent 真实轨迹里挖出来的，不是人工构造的任务描述。这个区别挺实在。

**二是那条数据流水线**。 近 10 万个可执行任务、39.2 万条轨迹、15.6 万个带效用标签的正例对，还配了两个 benchmark 和公开的 965k 语料库。这个工程量是全篇最值钱的部分，别人想复现或者接着做，门槛直接被拉低了。

**三是效用导向的监督设计**。 局部执行窗口 + 相关性/采纳/推进三判据 + 不看最终 reward，让"检索结果的用处"变成了可标注的东西。masked InfoNCE 只是个配套的小修补。

水分也得点出来：

**自建评测集的选择偏差**。 SkillBench-Venus-E 是按技能效用筛过的任务，Table 1 那个 +42.55 pp 的 gap 是筛选条件的结果。在这种"对技能友好"的题上刷出 +6.3%，跟在随机真实任务上刷出 +6.3%，含金量不一样。作者补了 SkillEval-v1、SkillsBench、Ant ToolCenter 三组外部评测，算是做了对冲，但主结论的数字还是来自自建集。

**全链路 LLM 裁判，缺人工校验**。 任务生成、验证器、可解性、grounding audit、效用标注、正例复核，一路都是模型判模型。有一处我还没完全看懂：rubric judge 判"采纳"要求技能内容与后续动作有具体对应，但 Agent 的推理文本本身也可能只是复述了技能里的词，并没有真去执行——这种"看起来用了"的假阳性怎么区分，论文没展开。

**6.3% 是相对涨幅、26.4% 是降幅的算术平均**。 两个数都没问题，但宣传时容易被读成"绝对提升 6.3 个点"和"一致省下四分之一调用"。三个模型的降幅从 14.9% 到 35.7%，跨度不小。

**BM25 这个基线太强了**。 在 agent queries 上它赢过所有 dense baseline，在端到端上平均得分也赢过除 Skill-Venus 外的全部模型。如果你的技能库规模只有几千条、查询又短，先老实上 BM25 + 一个轻量 reranker 可能性价比更高。论文自己也在 5.2 节承认了这一点。

还有个更根本的追问没解决：**技能库本身的质量治理**。965k 个技能是从公开来源合并去重来的，里面有多少互相冲突、过时、甚至有害的 SOP？论文的安全讨论基本是空的。Appendix E 的 meta-skill 会 `fetch` 下完整的 SKILL.md 和脚本让 Agent 照着跑，而 Anthropic 那边的建议一直是从可信来源安装、装之前审一遍脚本和依赖。检索越准，把不可信技能精准送进 Agent 上下文的概率反而越高。这块要是补上 provenance 和信任分级，说服力会强不少。

---

## 💡 九、如果你也在做 Agent 技能系统

聊点能直接搬走的。

**先把查询日志按"谁发的"分开看**。 这篇最扎我的数据是 BM25 打赢一群专用稠密模型。别急着训检索器，先统计一下线上查询里有多少是用户原始任务、多少是 Agent 执行中发出的短查询。如果后者占比高，你的训练集八成错配了。

**监督信号别只盯最终成败**。 长任务里 reward 太稀，语义相似度又太虚。取一个"动作后 5～10 步"的局部窗口，判"用没用上、有没有推进"，是个性价比不错的中间尺度。做 A/B 的时候记得留一组人工抽检，别让 LLM 裁判自说自话。

**对比学习里先查假负例**。 只要你的数据存在"多查询共享同一个正例"（技能、工具、FAQ 场景几乎必然），标准 InfoNCE 的 in-batch negatives 就会制造冲突梯度。把已知正例集合从负例池里减掉，一行代码的事，可能比换基座模型收益大。

**给 meta-skill 写明确的停止条件**。 "找到能用的就停""多数任务 5 次以内""独立需求拆开查"这几条提示词，直接决定了调用成本和上下文噪声。检索器和这份提示词要一起调，单看检索指标会偏。

**评测集别只造对自己有利的题**。 按效用筛任务能放大区分度，但一定要配一组未筛选的外部集，并老实报告那些"方法没机会发挥作用"的场景。论文在附录 C 的做法可以照抄。

回到开头那个卡在 Parquet 分区写法上的 Agent。它需要的不是开场那三个看起来相关的技能，是有人允许它在撞墙那一刻自己再问一句。Skill-Venus 把这件事从一句口号，变成了一条能复现的数据流水线、一份能跑的 `SKILL.md`、和两个能测的 benchmark。至于 0.6B 的检索模型本身，倒没那么要紧。

真正留下来的问题是：当 Agent 开始自己决定"我缺什么能力"，我们该怎么写那套能力库的准入规则？

---

## 🔗 参考与资源

- 论文：[Skill-Venus: Towards Agent-Oriented Skill Search, arXiv:2611.38132](https://arxiv.org/abs/2611.38132)
- 代码与 benchmark：[inclusionAI/Skill-Venus](https://github.com/inclusionAI/Skill-Venus)；模型与数据：[HuggingFace collection](https://huggingface.co/collections/inclusionAI/skill-venus)
- 前置与同期工作：SkillRet（arXiv:2605.05726）、SkillRouter（arXiv:2603.22455）、R3-Skill（arXiv:2606.03565）、SkillsBench（arXiv:2602.12670）、SKT / SkillEval-v1（arXiv:2608.02287）、SkillBrowser（arXiv:2610.23554）、JitSkill（arXiv:2611.01701）
- 检索与训练背景：Qwen3 Embedding（arXiv:2506.05176）、CPC / InfoNCE（arXiv:1807.03748）、Uplift-RAG（EMNLP 2025）、Beyond Relevance: Utility-Centric Retrieval（SIGIR 2026）、Learning to Retrieve from Agent Trajectories（SIGIR 2026）
- 工程背景：Anthropic Agent Skills 与 Claude Code 的渐进式披露机制、Skills over MCP 按需加载

---

觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我
