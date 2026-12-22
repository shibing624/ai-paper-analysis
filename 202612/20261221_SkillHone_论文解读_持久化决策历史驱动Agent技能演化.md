# 别只留最终版 SKILL.md 了：SkillHone 用权限隔离与决策历史，让 Agent 技能越用越稳

你有没有遇过这种让人血压飙升的场景？

上个月你花了一周给 Coding Agent 攒出一套检索 Skill，写清了调用步骤、错误处理和几个辅助脚本，上线跑得挺稳。两周后上游搜索接口开始限流，另一个 Agent 进来修了一版，加了 `fallback()` 切备用源；又过一个月接口字段改版，新开的 session 顺手删掉备用逻辑、换成了读缓存 `cached()`；结果第三个月老接口彻底下线，接盘的 Agent 翻完代码只看到当前文件，压根不知道前面两次改动的来龙去脉，二话不说又把已经被证伪的 `fallback()` 写了回去。

兜兜转转三个月，Skill 没变强，代码库倒是堆满了一层又一层"考古补丁"。

说实话，这个问题我之前在维护线上工具链 Skill 的时候踩过一模一样的坑。大家现在都在卷怎么自动生成 Skill、怎么用进化搜索刷高单次 Benchmark 分数，却几乎没人管**写完之后怎么持续维护**。直到翻到 EMNLP 2026 Industry Track 这篇 **SkillHone**，我才觉得终于有人把这件事当成正经的软件工程问题来做了。

---

## 🎯 核心摘要

现有 Skill 优化只留最终文件、丢掉试错上下文，环境一变后续 Agent 便反复踩坑。SkillHone 通过双仓库权限隔离与脱敏报告防作弊，并用持久化决策历史留存每轮诊断、改动、证据与裁决。纯开放网页下，它 GAIA 达 64.6 分（超商业基线 15.8 分），WebWalkerQA-EN 达 66.4 分，迁移 Sonnet 4.6 冲至 72.4 分，7 个内部场景均涨 18.8 分。这不是算法突破，而是精准的工程纠偏。

---

## 📖 论文信息

- **论文标题**：SkillHone: A Harness for Continual Agent Skill Evolution Through Persistent Decision History
- **作者**：Zhiwei Li, Yong Hu
- **机构**：WeChat, Tencent Inc., China
- **发表信息**：EMNLP 2026 Industry Track（pp. 1819–1829）；arXiv: `2606.08671`（v1 提交于 2026-06-07，v4 修订于 2026-10-29）
- **论文链接**：[arXiv:2606.08671](https://arxiv.org/abs/2606.08671) | [ACL Anthology](https://aclanthology.org/2026.emnlp-industry.105/)
- **开源仓库与项目页**：[GitHub: Tencent/SkillHone](https://github.com/Tencent/SkillHone)（MIT 协议） | [Project Page](https://zwlijay.github.io/SkillHone-Project)

---

## 🧠 痛点起底：为什么"只留最终产物"的 Skill 优化注定越改越乱？

在 Claude Code、Codex、Hermes 这类现代 Agent 运行时里，Skill 早就不是一段孤零零的 System Prompt 了。它是一个可按需加载的完整技能包，里面塞着入口指令 `SKILL.md`、可执行脚本、参考文档、输出模板和校验用例。

但一个能真正在生产环境扛事的 Skill，从来不是一锤子买卖。哪怕刚写出来那几天，你也得不停补边界条件、修脚本报错；上线之后更麻烦，外部 API 限流、网页结构改版、上游接口废弃、业务字段微调，几乎每周都在发生。

现有自动改进 Skill 的路子，大致分两派。一派是像 Anthropic 开源的 **Skill-Creator** 这种合成式构造：给任务描述和样例，帮你拼出一份能加载的 Skill，然后交付给后续 session；另一派是像 **GEPA** 以及基于它做的 **Hermes-SE**（Hermes-Agent-Self-Evolution）这种反射式进化搜索：在一次有界运行里反复变异 Prompt、跑评测打分、择优保留。

这两派在"一次性从 0 到 1 做出好 Skill"上都挺好用，但它们共用一个隐含假设——**优化的终点是一份静态的最终产物**。

![图1：只保留最终产物的 Skill 演化在环境漂移下的上下文丢失问题](https://www.mulanai.com/fs/files/1221_5dae1de7_index.jpg)

*图1：论文 Figure 1 展示的典型失忆现场——当环境依次遭遇限流（Rate Limit）、API 变更（API Change）和接口废弃（API Deprecated）时，缺乏决策历史的后续 Agent 只看得到最新快照，在 Skill $t+2$ 阶段顺手又把早就失效的旧补丁 `+ fallback()` 写回去了。*

你想想看，这和软件工程里"不写 Commit Message、不留 Issue、不记 PR 评审意见，只把最终代码打包丢给下一任接手"有什么区别？

新拉起来的 Agent session 记忆是清零的。它既不知道上一版为什么这么写，也不知道哪些替代方案早已被评测证伪，甚至连评估报告对应哪类故障都不清楚。结果就是局部看似合理的补丁，一落盘就把前人踩坑换来的护栏掀翻了。

SkillHone 想解的核心命题很直接：**当 Skill 必须跨多个开发 session 持续演进时，怎么让后续 Agent 既继承最新代码，又继承完整的修改动机与验证上下文**？

---

## 🏗️ SkillHone Harness：把"出题人"和"改代码的人"按权限物理隔开

聊完痛点，直接看架构。如果用一句话概括 SkillHone 的 Harness 设计，其实特别像高风险软件研发加考场隔离：**让改 Skill 的人看不到标准答案，让看得到标准答案的人改不了 Skill，中间只递一张脱敏后的体检报告**。

![图2：SkillHone 整体架构图，展示双团队权限隔离、双仓库布局、Git 仓库操作与持久化决策历史时间线](https://www.mulanai.com/fs/files/1221_ae75ec6d_framewor.jpg)

*图2：论文 Figure 2 完整架构。顶部由通用 Agent Runtime（如 Claude Code、Codex）按需拉起角色受限的子智能体；左侧优化团队维护 Skill Repository 与 Failure Wiki，右侧评估团队操作 Skill-Eval Repository 并产出脱敏 Reports；底层所有改动通过 Wiki、Issue、Branch、PR、Actions、Merge 沉淀为按时间轴串联的 Persistent Decision History。*

论文把整套 Harness 形式化为一个三元组：

$$\mathcal{M} = (\mathcal{T}_{\mathrm{opt}}, \mathcal{T}_{\mathrm{eval}}, \mathcal{D})$$

拆开来看，这里面有四个环环相扣的工程设计，缺一个都会漏风。

### 1. 双仓库架构：技能资产与评估资产彻底分家

SkillHone 硬性维护两个相互关联、但边界分明的独立仓库：

| 仓库维度 | Skill Repository（$\mathcal{R}_s$） | Skill-Evaluation Repository（$\mathcal{R}_e$） |
| :--- | :--- | :--- |
| **存放内容** | 当前 `SKILL.md`、辅助脚本 `scripts/`、参考文档 `references/`、输出模板、Failure Wiki 与历史决策记录 | 练习探针（practice probes）、标准答案（oracle targets）、校验器（validators）、来源元数据、回归测试集与原始执行轨迹（traces） |
| **写权限归属** | 仅优化侧 $\mathcal{T}_{\mathrm{opt}}$ 可修改 | 仅评估侧 $\mathcal{T}_{\mathrm{eval}}$ 维护与运行 |
| **对方可见性** | 评估侧只读运行，绝不能往里写文件 | 优化侧**严禁直读**，只能收到经过脱敏的聚合故障报告 |
| **核心职责** | 承载可迁移、可发布的完整技能包 | 提供防泄漏、可复现的实践反馈与防回归门禁 |

很多团队做 Agent 自动优化时，习惯把测试题和脚本塞在同一个目录下图省事。我的第一反应是：只要模型能 `ls` 到测试集目录，大模型那种"顺手翻一下答案再改代码"的投机本能根本拦不住。拆成两个仓库，先把物理边界画死，这一步非常务实。

### 2. 结构性角色隔离：权限定规矩，而不是靠 Prompt 劝善

有个细节读下来让我觉得作者真写过不少生产代码：SkillHone **没有**硬编码一套固定的多智能体编排框架，而是要求宿主运行时能按需动态派发（on-demand dispatch）权限受限的 subagent。

正因如此，它不绑定某一家特定平台，Claude Code、Codex、Hermes 只要能起子任务并限制工具权限，就能直接跑起来。论文附录 Table 5 列出了运行中自然涌现的 10 种派发角色模式，但作者讲得很透——真正起作用的不是给子智能体贴的"角色人设标签"，而是它所属团队的**读写权限硬边界**：

- **优化侧团队**（$\mathcal{T}_{\mathrm{opt}}$，含 Proposer、Explorer、Developer、Reviewer、Decider）：可以读当前 Skill、检索历史决策和 Failure Wiki、去外部查可复用模式、修改整个技能包（`SKILL.md` 加脚本一起改），并基于证据拍板是否合入；但**彻底拿不到**未脱敏的探针标准答案、校验脚本和原始轨迹。
- **评估侧团队**（$\mathcal{T}_{\mathrm{eval}}$，含 Executor、Diagnoser、Reporter、Auditor）：能拉起待测 Skill 跑探针、对着标准答案和完整执行轨迹分析死因、核对评估一致性，并起草脱敏报告；但**没有任何权限**改动 Skill 仓库，也不能替优化侧做合入决定。

顺手提一句开源仓库的落地做法：`Tencent/SkillHone` 在完整 Benchmark 模式下，会把 Skill 仓库克隆到**父目录不含 Eval 仓库且清空了 Git remote** 的临时目录里跑修复，再把干净的 commit 导入原分支。文档也坦诚说明，这防的是意外串读同级目录，并非对抗性的容器或虚拟机沙箱隔离。这种不夸大安全边界的克制，挺加分的。

### 3. 脱敏报告机制：怎么堵死"背题作弊"这条歪路？

单有双仓库还不够，反馈到底怎么跨墙传过去？

在评估仓库里，每条探针由任务实例 $x_k$、标准答案 $y_k$、校验器 $\phi_k$ 和来源元数据 $\pi_k$ 组成。评估侧运行当前技能包 $S_t$ 得到校验结果后，必须过一道脱敏函数，再把报告递给优化侧：

$$m_k = \phi_k(A(x_k; S_t), y_k), \quad \tilde{E}_t = \mathrm{Redact}\!\left(\{x_k, y_k, \phi_k, \pi_k, m_k\}_{k=1}^{K}\right)$$

这道 $\mathrm{Redact}$ 干的事情非常关键：它只向优化侧暴露**聚合后的通过率、归类好的失败模式和诊断假设**，把具体的标准答案 $y_k$、校验器内部逻辑 $\phi_k$ 和原始执行日志全部拦在墙外。

为什么非得这么麻烦？你想想看，如果不脱敏，直接把错题和标准答案塞给 Claude Opus 4.6，它分分钟写出针对那 20 道开发题的正则特判——探针分直接拉满，一上测试集立刻露馅。后面的消融实验也证实了这点：拆掉隔离墙，GAIA 直接掉 **6.4 个点**。

### 4. Dispatcher 路由机制：只做邮差，不做裁判

三元组里的 $\mathcal{D}$（Runtime Dispatcher）定位很克制——它只是**消息路由器，而不是决策权威**。每轮迭代里，Dispatcher 按需拉起权限受限的子智能体，在双仓库之间流转脱敏报告 $\tilde{E}_t$ 与评审请求，并归档通过的变更；它既不直接改 Skill 代码，也不碰未脱敏答案，所有裁决留在各自权限边界内完成，保证历史记录可审计。

---

## 🔧 持久化决策历史：为什么 `git diff` 远远不够？

如果说权限隔离解决的是"单轮别作弊"，那 **Persistent Decision History** 解决的就是整篇论文的灵魂命题——**跨 session 别失忆**。

SkillHone 把每一次演化步骤，都固化为一条结构化的四元组决策记录：

$$h_t = (q_t, r_t, e_t, o_t)$$

这四个字段分别对应工程排查里的完整因果链：
- $q_t$（**Diagnosis 诊断**）：优化侧看了脱敏报告后，判断当前 Skill 到底病在哪；
- $r_t$（**Candidate Revision 候选修改**）：为治这个病开出的整包改动，不仅改 `SKILL.md` 文案，还包括新增或修补 `scripts/` 里的可执行脚本；
- $e_t$（**Redacted Evidence 脱敏证据**）：评估侧拿新版本跑完探针后返回的脱敏验证结果；
- $o_t \in \{\textsc{accept}, \textsc{revise}, \textsc{reject}, \textsc{defer}\}$（**Outcome 裁决**）：接受合入、打回继续改、直接否决，还是暂时挂起。

运行到第 $t$ 轮时，累积下来的历史集合就是 $\mathcal{H}_t = \{h_1, \ldots, h_t\}$。整个主循环（对应论文 Algorithm 1）用伪代码写出来非常清爽，甚至有点"大道至简"的味道：

```python
# SkillHone 主演化循环（对应论文 Algorithm 1）
history = []  # H_0
skill = S_0

for t in range(T):
    # 1. 评估侧在隔离环境跑探针，仅导出脱敏报告
    redacted_report = eval_team.run_and_redact(skill, eval_repo)

    # 2. 优化侧检索过往决策历史 H_{<t}，避免重复踩坑，提出诊断与整包补丁
    relevant_history = opt_team.retrieve(history, redacted_report)
    diagnosis_q, candidate_r = opt_team.diagnose_and_propose(
        skill, redacted_report, relevant_history
    )

    # 3. 评估侧独立验证候选补丁，回传脱敏证据
    evidence_e = eval_team.verify_candidate(skill, candidate_r, eval_repo)

    # 4. 在权限边界内做出裁决：accept / revise / reject / defer
    outcome_o = opt_team.decide(diagnosis_q, candidate_r, evidence_e, relevant_history)
    if outcome_o == "accept":
        skill = apply_patch(skill, candidate_r)

    # 5. 无论成败都落盘记录，供未来 session 审计与复用
    history.append((diagnosis_q, candidate_r, evidence_e, outcome_o))
```

看到这里有人可能会问：我用 Git 管 Skill 不也有提交历史吗，`git diff` 和这个四元组差在哪？

差别大得去了，放张对比表一眼就能看明白：

| 对比维度 | 传统 `git diff` | SkillHone 决策历史（$h_t$ + Issue/PR/Wiki） |
| :--- | :--- | :--- |
| **回答的问题** | 代码**怎么**变了（删了几行、加了几行） | **为什么**改、**试过哪些**替代方案、**凭什么**合入或拒掉 |
| **失败尝试去向** | 未合入的分支往往被删掉或淹没在日志里 | `reject` / `defer` 同样留档，防止下一任 Agent 重复交学费 |
| **与证据的绑定** | 评测日志散落在本地终端或临时文件 | 脱敏评测证据 $e_t$ 直接关联具体 Issue 与 PR |
| **遇到回退怎么修** | 常常只能 `git revert` 整笔撤回，连好改动一起误杀 | 能精准拆出"坏掉的那半边"，把有效改动留下来 |

这可不是纸上谈兵。论文附录里那组 5 轮真实演化轨迹，我个人觉得是全篇**最有说服力**的证据。

![图3：SkillHone 与 Hermes-SE 在同一组练习探针上跨 5 轮迭代的准确率演化轨迹对比](https://www.mulanai.com/fs/files/1221_3a666558_trajecto.jpg)

*图3：论文 Figure 4 展示的 5 轮探针准确率曲线。两者从同一个 30% 的初始种子（仅含 wiki 搜索）出发：SkillHone（实线）在两次回退后均通过定向手术式修改迅速反弹至 70%；Hermes-SE（虚线）仅改单文件正文并靠标量信号整包取舍，连跳过 3 个变体后停在 40%，落后整整 30 个百分点。*

对照附录仓库记录，逐轮看 SkillHone 怎么把分数拉上去：

- **Seed**（30%）：原始种子只会搜 Wikipedia。
- **Iter 1**（PR #2，60%，涨 30 个点）：一口气改了 `SKILL.md` 加 6 个 shell 脚本（新增 `ddg_search.sh`、`wikidata_lookup.sh` 等），补齐 DuckDuckGo 备用检索、错误处理与时间管理——这是**整包脚本级优化**，不只是润色 Prompt。
- **Iter 2**（PR #4，50%，跌 10 个点）：引入 Python 检索、`fetch_url_jina.sh`、write-early 策略与过严的步数预算，分数回退。
- **Iter 3**（PR #12，65%，涨 15 个点）：换成标量优化器，Iter 2 跌 10 个点就直接整包丢弃；SkillHone 翻查前两轮 Issue 与 PR，开了合并 Issue（`#11 merge best of iter1 and iter2`），放宽预算、保留好用脚本，直接创出新高。
- **Iter 4**（PR #16，60%，跌 5 个点）：同时塞进更紧预算、姓名格式规范与新脚本 `scripts/wikidata_sparql.py`，小幅回退。
- **Iter 5**（PR #21，70%，涨 10 个点）：借助决策历史精准拆解归因，只把预算回退到 20，**原封不动保留姓名格式规范与 Wikidata SPARQL 脚本**，准确率立刻冲到 70%。

反观同一组探针上的 Hermes-SE：第 1 轮涨到 50%，第 2~4 轮连试三个精简变体都在 25%~30% 被跳过，第 5 轮收在 40%。

这就是"外科手术式回滚"和"黑盒整包盲猜"的鸿沟。

---

## 📊 实验拆解：数据确实能打，但有几个细节得扒开了看

先交待清楚实验盘子，免得只看数字被带偏节奏。

作者选了深度信息检索（Deep Research）作为主战场，理由很实在：开放网页搜资料本来就充斥着限流、403、页面改版和多跳校验，最考验 Skill 的持续演化能力。评测集用的是 **GAIA 文本验证子集**（偏重多步检索与事实核验）和 **WebWalkerQA-EN**（偏重网页跳转与信息抽取）。

实验架构上，作者特意做了**研发控制器与执行基座分离**：
- **开发期控制器**（负责读反馈、诊断、改 Skill）：**Claude Opus 4.6**；
- **执行与评测基座**（负责跑 Skill 并出最终分数）：**Qwen3.6-35B-A3B**；
- **驱动演化的开发数据**：只从 **WebShaper** 公开数据集采样了 **20 条样本**（与 GAIA、WebWalkerQA-EN 严格不相交）；
- **起始技能池**：所有开放网页方法共用从 ClawHub 和 SkillHub 挑出来的 10 个社区搜索 Skill（包括 `web-pilot`、`web-content-fetcher`、`scholar-search`、`ddgs-search`、`deep-research-pro` 等）。

### 主实验：不装商业搜索栈，反超商业 Deep-Research Agent？

| 评测设定 | 系统 | GAIA L1 | GAIA L2 | GAIA L3 | GAIA Avg | WebWalker Easy | WebWalker Med | WebWalker Hard | WebWalker Avg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Curated search** | deep-research agent | 61.9 | 47.0 | 26.3 | 48.8 | **58.5** | 62.3 | 67.1 | 63.2 |
| **Raw open-web** | Existing-Skills | 64.3 | 33.3 | 21.1 | 41.7 | 51.2 | 48.5 | 52.6 | 50.2 |
| **Raw open-web** | Skill-Creator | 64.3 | 37.9 | 21.1 | 44.1 | 36.6 | 36.9 | 40.8 | 38.1 |
| **Raw open-web** | Hermes-SE | 73.8 | 40.9 | **31.6** | 50.4 | 53.7 | 51.5 | 55.3 | 53.0 |
| **Raw open-web** | **SkillHone** | **76.2** | **66.7** | **31.6** | **64.6** | 53.7 | **69.2** | **68.4** | **66.4** |

*表1：GAIA（文本验证集）与 WebWalkerQA-EN 主实验准确率（单位：%），所有开放网页方法均以 Qwen3.6-35B-A3B 为固定执行基座。*

看到这张表的时候，我盯着几个反差特别大的数字愣了好一会儿：

1. **胜负全在中高难度档**：GAIA 上 SkillHone 超越 Hermes-SE 14.2 个点，几乎全靠 L2 从 40.9 冲到 **66.7**；WebWalkerQA-EN 更有意思——Easy 档 SkillHone（53.7）甚至**打不过**商业 deep-research agent（58.5），全靠 Med.（69.2）和 Hard（68.4）反超 3.2 个点。简单题拼商业搜索能不能一枪命中，到了多跳检索、页面失败切换备用源与交叉核验，决胜的才是 Skill 编排出的流程和兜底脚本。
2. **Skill-Creator 在 WebWalkerQA-EN 上反倒退了**：直接加载 10 个社区技能包（Existing-Skills）还能拿 50.2，跑完 Skill-Creator 却跌到 **38.1**（掉了 12.1 个点）。没有严格门禁和历史对比的一次性重写，极容易把原本好用的工具细节"改丢"。
3. **两个公平性追问**：论文里的商业 deep-research agent 没有具名，外人无从核验其检索栈强弱；而且开发期控制器用的是顶配 **Claude Opus 4.6**，让顶级闭源模型替 35B MoE 小模型打磨技能包，多少带着"强师写攻略"的红利。如果把控制器换成开源小模型，诊断质量会掉多少？论文没补这组消融。

### 跨基座迁移：到底是"技能强"，还是"迁就了 Qwen 的脾气"？

很多 Prompt 优化论文都有个暗病：在模型 A 上刷得飞起，换到模型 B 上直接失效。SkillHone 专门测了一把零再优化的跨基座迁移——把 Qwen3.6-35B-A3B 时期磨出来的整套 Skill bundle 原封不动挪给 **Claude Sonnet 4.6** 跑 GAIA。

![图4：各方法产出的 Skill 包从 Qwen3.6-35B-A3B 零微调迁移到 Claude Sonnet 4.6 后的 GAIA 准确率对比](https://www.mulanai.com/fs/files/1221_77661338_gaia_tra.jpg)

*图4：论文 Figure 3 跨基座迁移结果。在 Claude Sonnet 4.6 上不做任何额外优化，SkillHone 直接冲上 72.4%，依然稳压 Hermes-SE（62.2%）、Existing-Skills（56.7%）和 Skill-Creator（48.0%）。*

这组数据含金量挺高的：换到更强的 Claude Sonnet 4.6 后，SkillHone 从 64.6 涨到 **72.4**，比 Hermes-SE（62.2）高出 **10.2 个点**，比 Existing-Skills（56.7）高出 **15.7 个点**，比 Skill-Creator（48.0）更是拉开了 **24.4 个点**的差距。

这说明演化沉淀下来的东西，不是什么玄学措辞，而是真正通用、可迁移的检索编排流程、SPARQL 查询脚本和容错机制——换了更聪明的执行大脑，好流程照样能放大它的实力。

### 双机制消融：谁贡献了大头？

| 变体配置 | GAIA Avg | WebWalkerQA-EN Avg |
| :--- | :---: | :---: |
| **SkillHone 完整版** | **64.6** | **66.4** |
| 去掉决策历史（保留角色隔离） | 51.2（降 13.4） | 55.5（降 10.9） |
| 去掉角色隔离（保留决策历史） | 58.2（降 6.4） | 61.1（降 5.3） |

*表2：双核心机制消融实验（单位：%），执行基座同为 Qwen3.6-35B-A3B。*

结果切得非常干净：
- **拿掉决策历史**，GAIA 暴跌 **13.4 个点**、WebWalkerQA-EN 掉 **10.9 个点**，几乎一脚踹回了 Hermes-SE（50.4 / 53.0）的水平。说明没有持久化历史做手术式迭代，光靠隔离跑标量反馈，天花板就卡在这儿了。
- **拿掉角色隔离**（保留历史，但允许单个子智能体同时看 Skill 代码和未脱敏评估资产），GAIA 掉 **6.4 个点**、WebWalkerQA-EN 掉 **5.3 个点**。大约贡献了三分之一的增益，而且掉分原因直指过拟合——一旦优化者能偷看那 20 条 WebShaper 探针的原题和标准答案，它写出来的补丁就开始往这 20 道题贴合，泛化能力立刻打折。

### 算一笔工程账：Token 消耗与性价比（v4 新增亮点）

EMNLP 正式版（v4）在附录补了开发成本账单，这点我很欣赏——工业论文不算账就是耍流氓。

| 指标 | Hermes-SE | SkillHone |
| :--- | :---: | :---: |
| 相对 Skill-Creator 的双基准平均增益（个点） | 10.6 | **24.4** |
| 每美元换取的增益（pp/USD） | 0.420 | **0.845** |
| 每涨 1 个点的成本（USD/pp） | 2.38 | **1.18** |
| 总开发成本（USD） | 25.22 | 28.89 |
| 模型调用次数 | 690 | 627 |
| 输入 Token 总量（Input tokens） | 1.48M | **39.9M** |
| 输出 Token 总量（Output tokens） | 0.78M | **0.21M** |

*表3：Hermes-SE 与 SkillHone 的开发资源与成本效率对比（数据源自论文附录 Table 4）。*

等等，看到 `39.9M` 对比 `1.48M` 时，我忍不住挑了下眉。输入 Token 飙到将近 **27 倍**，总账单却只贵了不到 4 美元（28.89 vs 25.22），因为 SkillHone 只打局部补丁、输出 Token 反而不到对手三分之一（0.21M vs 0.78M），叠加低输入单价与缓存，每涨 1 个点的成本只要 **1.18 美元**（Hermes-SE 2.38 美元）。但隐患也摆在眼前：**5 轮迭代就吃掉 39.9M 输入 Token**，跑满几十轮后历史账单会不会失控，论文还没给答案。

### 内部生产场景部署：7 个工具分析任务平均涨 18.8 个点

除了公开检索榜，作者还在内部 7 个高频工具分析场景（去标识化请求 + LLM 标注加人工复核的固定精确匹配集）上做了实测：

| 内部工具分析场景 | 相对初始 Seed Skill 的准确率增量（个点） |
| :--- | :---: |
| Counting（计数统计） | +30.0 |
| Aggregation（聚合分析） | +26.3 |
| Structure parsing（结构解析） | +25.0 |
| Density estimation（密度估计） | +23.1 |
| Span retrieval（片段检索） | +21.5 |
| Filtered ranking（过滤排序） | +5.9 |
| List filtering（列表过滤） | +0.0 |
| **7 场景均值** | **18.8 个点** |

*表4：7 个内部工具分析场景的部署增量数据（Optimized 减去 Seeded 准确率，单位：百分点）。*

7 个场景里 6 个都涨了，前 5 个全在 **20 个点以上**，均值 **18.8 个点**很能打。但冷静看也有两处约束：表格只给了增量 $\Delta$、没给绝对基线，看不出起点高低；`List filtering` 零增长也说明，步骤简单清晰的 Skill 本身已近天花板，演化的红利主要出在"初始流程留白多"的复杂分析任务里。

---

## 🔬 横向对比：放在 2026 年的 Skill 演化版图里，它站在哪？

今年围绕 Agent Skill 自动演化冒出来不少代表性工作，容易让人看花眼。顺着这几篇的公开资料和论文，拉一张横向对照表，就能看清 SkillHone 的真实站位：

| 维度 | Skill-Creator（Anthropic） | GEPA（ICLR 2026） | Hermes-SE（Nous Research） | SkillTide（arXiv:2612.04441） | SkillHone（EMNLP 2026 Industry） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心范式** | 任务描述到 Skill 的合成与单轮迭代 | 反射式进化搜索 + Pareto 前沿 | 基于 DSPy + GEPA 的单次运行自演化 | 面向生产 ML 平台的线上反馈数据飞轮 | 权限隔离 + 持久化决策历史的持续治理框架 |
| **优化对象粒度** | 单个 Skill 产物 | 任意可打分文本（Prompt/代码/配置） | 主要聚焦 `SKILL.md` 指令与工具描述 | 多 Skill 库（20 技能 / 362 工具）规范与代码 | 完整 Skill 仓库（`SKILL.md` + 脚本 + 引用 + 测试） |
| **防过拟合与评估机制** | 依赖用户交互与轻量试跑 | 训练/验证集划分 + 标量打分与轨迹反馈 | 冻结划分 + 独立 Holdout + 成对置换检验（$p \lt 0.05$） | 线上多轮日志重构用例 + 只读回放 + 状态模拟 + 回归门禁 | 双仓库权限隔离 + 脱敏报告 $\mathrm{Redact}$ + 独立 `probe`/`pr_val`/`test` 门禁 |
| **跨 Session 决策记忆** | 无（仅交付最终文件） | 仅限于单次搜索树与前沿状态 | 输出单次 `skill.diff` 与 `metrics.json`，无跨期决策图谱 | 沉淀归因与线上历史行为基线 | 四元组 $h_t = (q_t, r_t, e_t, o_t)$ 落地为 Issue/PR/Wiki 持久化历史 |
| **典型适用场景** | 从 0 到 1 快速起草新 Skill | 通用黑盒文本与单次基准刷优 | 离线有黄金数据集的指令调优 | 大规模企业级多工具平台的持续在线运维 | 单个核心 Skill 的长期开发、故障修复与防泄漏迭代 |

这么一摆开，定位就清晰多了。

如果说 GEPA 和 Hermes-SE 更像把**优化算法**做到极致，SkillTide 解决的是**线上脏流量怎么变成干净评测集并驱动大规模多技能飞轮**，那 SkillHone 切入的恰好是中间最缺的那一块工程拼图——**一套轻量、通用、以 Git 为载体的单 Skill 持续编辑与版本治理工作流**。

---

## ⚠️ 开源工程视角与明确边界：能直接拿来当治理层吗？

翻完公开仓库 `https://github.com/Tencent/SkillHone` 的文档，咱们直接聊一个最实际的问题：**如果想给团队搭一套 Skill 编辑与版本治理设施，SkillHone 到底有多好用，边界又划在哪**？

### 1. 作为 Skill 版本治理基础设施，可复用性确实高

SkillHone 最聪明的一步，是没有另造晦涩的专有数据库，而是直接复用工程师每天都在用的工具原语：**每个 Skill 独立一个 Git 仓库，每次演化落在本地 Issue、Branch、回归测试、Local PR 和 Per-Skill Wiki 上**，配合 SQLite 管评测门禁、本地 Workbench 做集中审阅。

开源版拆出的**两条并行路径**也非常贴合实际开发流：
- **Runtime Maintenance**（默认快模式）：干活撞见缺脚本、引用损坏、API 漂移，直接提本地 Issue、往 `.test/` 补最小回归测试、拉分支修完整包，测过就开本地 PR 等审阅，不用先憋 Benchmark。
- **Evaluation-Driven Optimization**（完整 Benchmark 模式）：启用论文里的双仓库方案。`skillhone benchmark init` 会锁死 Eval 仓库 Commit 与 `probe`/`pr_val`/`test` 指纹，探针门禁过关才动用私有 `pr_val`，仅当达标且验证集回退不超过 2 个点才建本地 PR。

它遵循 `agentskills.io` 规范，兼容 Codex、Claude Code、Cursor、Pi、ZCode、OpenClaw、Hermes，默认沿用宿主当前 Agent 与账号（DeepSeek Harness 为可选托管执行器），**默认只开本地 PR、不自动合入、永远不自动推送代码**。这套"AI 跑腿、人把 Merge 闸门"的克制设计，完全可以直接搬进团队的内部治理规范。

### 2. 边界同样清晰，别指望它包打天下

夸完工程落地，也得把几块硬伤摆在台面上：

**第一，单 Skill 孤立演化的硬边界**。论文在 Limitations 里坦言，目前只能**孤立演化单个 Skill**。但真实企业级 Agent 往往同时挂载二三十个 Skill——检索 Skill 写出的临时文件要交给解析 Skill 读，分析与报表 Skill 共用一套数据库配额。孤立改好 Skill A，很可能悄悄破坏 Skill B 的前置假设，或让多个 Skill 在共享限流点上互相踩踏。多 Skill 协同演化、依赖检测和共享资源冲突消解，目前仍是空白。

**第二，长周期下的历史膨胀与记忆过时风险**。说实话，这块我自己也还在摸索，没想出特别优雅的解法。5 轮迭代已经烧了 39.9M 输入 Token，维护半年攒下上百条 Issue 和 PR 后，怎么精准召回不爆上下文？更棘手的是，**半年前否决某方案的理由（比如当时某接口限流），半年后环境变了可能早已失效**。没有衰减与定期归档机制的决策历史，反而可能误导新 Agent 拒掉本来已经可行的新方案。

**第三，高质量探针与校验器仍是人力重资产**。双仓库隔离和脱敏报告的前提，是评估仓库里得有靠谱的探针 $x_k$ 和校验器 $\phi_k$。在复杂业务流里，持续维护一套不漂移的验证集，往往比改 Skill 本身更费人效。把 SkillTide 的"线上日志自动抽 case"与 SkillHone 的"本地 Git 决策治理"拼起来，或许才是下一阶段更完整的解法。

---

## 💡 我的判断与工程落地建议

通读论文和开源仓库后，我的判断很明确：**它不是靠新奇数学公式炫技的论文，而是一份写给 Agent 工程师的防失忆治理说明书**。它用双仓库防偷看、脱敏报告防背题、四元组决策历史防复发，把原本玄学的 Prompt 调优拽回了 Issue、PR、单测和 Code Review 的正轨。

如果你正在团队里推进 Agent Skill 建设，有三条可以直接落地的建议：

1. **先把只存结果改成留存完整决策链**：就算暂不引入 SkillHone，也建议给团队 Skill 仓库立条铁律——每次改 `SKILL.md` 或脚本，必须在 Issue 或 Wiki 里写清触发故障、否决过的方案和验证样本，单这一条就能挡掉大半重复踩坑。
2. **日常小修走快模式，核心能力冲分走双仓库**：文档过时、脚本报错这类确定性 Bug，走单仓 Issue 加 `.test/` 回归测试与本地 PR 快速闭环；批量打磨核心能力时再开双仓库隔离与脱敏报告。
3. **合入主干前补一道跨 Skill 冒烟测试**：既然单 Skill 演化管不住跨技能耦合，合并本地 PR 前务必跑一遍端到端集成测试，防止修好上游检索却把下游解析带崩。

Agent 的上限由基座模型决定，但它能不能在真实业务里越用越顺手，拼的往往就是这些绕不开的工程治理细节。多 Skill 协同演化与决策历史遗忘机制接下来怎么破局，值得持续盯紧。

---

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
