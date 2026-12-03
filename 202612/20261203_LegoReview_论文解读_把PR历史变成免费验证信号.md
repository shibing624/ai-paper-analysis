# 代码评审没有测试可以跑，那就让 55 万个 PR 自己给自己打分

你让 Agent 写个功能，跑一遍测试就知道对不对，绿的通过、红的挂掉，信号干净得让人安心。可你让它 **review** 一段代码呢？它吐出来一句"这里可能有并发问题""这个命名容易误导"，你怎么判这句话对还是错？

跑测试是判不了的。评审意见是开放的自然语言，没有单元测试能覆盖一句"我觉得这个抽象不太好"。于是训练一个靠谱的 reviewer 就卡在一个很尴尬的地方：**你没法大规模地给训练轨迹打分，就没法筛选出高质量数据，就没法 scale**。

这篇 LegoReview 让我停下来的地方是，它没去造一个更聪明的裁判模型，而是回头看了一眼 GitHub——PR 历史里那些讨论、回复、后续 commit，本来就是人类花了十几年免费写好的标注。哪条意见被作者接受并改了，哪条被撤回、被明确驳回，全都在时间线上摆着。

我的第一反应是：这个信号确实存在，但真能干净到拿来当训练集过滤器吗？往下看，作者交出的答卷比我想的要扎实。

---

## 🎯 核心摘要

痛点很实在：代码评审的 finding 是开放文本，没有可执行测试当裁判，导致 verifiable review task 和 verified trajectory 一直扩不起来。LegoReview 的解法是把 PR 历史当验证信号——重建被评审那一刻的代码快照，从讨论、修订、review decision 里追踪每条 finding 的结局，标成 supported / opposed / uncertain，再用这个去筛 teacher 轨迹。从 556k 个已合并 PR 里，捞出 168k 个 review task 和 60k 条验证过的轨迹。效果也直给：只用 1k 条轨迹微调 Qwen3.5-35B-A3B-Base，LegoReview-Bench 的 F1 从 5.7 冲到 43.1；堆到 60k 是 56.1。迁移到写代码上，DeepSWE 26.5→31.9，SWE-bench Pro V2 Hard 62.8→70.6。

我的判断：这不是算法层面的底层突破，是一次相当漂亮的数据工程整合。真正值钱的是把"验证"从整体决策粒度下沉到单条 finding 粒度，以及那个让信号可信的快照对齐 + 确定性校验。做 Agent 训练数据的团队，这篇值得完整读一遍。

---

## 📖 论文信息

- **标题**：LegoReview: Scaling Code Review Data with Verification from Pull Request Histories
- **arXiv**：https://arxiv.org/abs/2612.00862 （arXiv:2612.00862，cs.SE）
- **作者**：Ruoyu Wang, Jierun Chen, Yuxin Jiang, Chaofan Tao, Shaowei Wang, Sidi Yang, Conghao Xiong, Yiming Du, Tiezheng Yu, Kim-Hui Yap, Lifeng Shang, Xiao-Hui Li, Haoli Bai
- **机构**：NTU、Huawei Technologies、HKU（论文公开署名）
- **提交日期**：2026 年 12 月 1 日
- **代码与数据**：github.com/LegoX/Lego-Review，Hugging Face 上的 Lego-X/LegoReview collection

先说个题外话，看到作者列表我笑了——这跟 SWE-Review 基本是同一拨人。顺着这条线往下读，你会发现这篇论文其实是在跟自己上一代方法较劲，后面聊消融的时候这一点会很关键。

![图1：LegoReview 总览](https://www.mulanai.com/fs/files/1203_d586dfa6_teaser.jpg)

*图1：论文 teaser。左边是 PR 历史里的三条线索——Reviewer Comments、Author Clarification、Follow-up Commit，Finding 1 被明确 reject 标成 Opposed，Finding 2 被后续 commit 修掉标成 Supported；中间是 167,960 个 task 的语言分布（Go 24.0%、Python 17.6%、Java 14.8%、Rust 12.5%、TypeScript 11.6%、C++ 8.9%、JavaScript 5.6%、C 5.2%）和 finding 类别分布；右边是 F1 从 Base 5.7 → 1k 43.1 → 60k 56.1 的 scaling 曲线，以及迁移到 coding 的 31.9 和 70.6。*

---

## 🤔 问题动机：为什么评审数据这么难扩

先把这行的家底摆清楚。

实现任务、修 issue、从零搭仓库，这几类任务的训练数据这几年扩得飞快，原因就一个：**有测试**。SWE-bench 系拿修 bug 的 PR 新增的测试去验 patch；SWE-smith 反过来，先把一个仓库的最新环境搭好，再在这个环境里批量注入 bug，一个仓库能产几百上千条任务，128 个 Python 仓库搞出 5 万条；SWE-Lego 走真实 + 合成混合，用测试驱动筛出合格实例，还加了步骤级错误掩码和课程学习。执行一遍测试，绿了就留，红了就扔，筛选逻辑机械、可规模化、几乎不要人。

评审完全不吃这套。一条 finding 是"这个 error handling 漏了边界情况"，你没法给它写个 assert。更麻烦的是，一条评审报告可能同时包含三条意见：一条真命中了缺陷，一条是无中生有的担心，还漏掉了另外两个问题。整体判"报告对/错"太粗糙，粒度得下沉到**单条 finding**。

之前不是没人试。CodeReviewer、Coral 直接拿人类评论当监督，但 TooNoisy 和 RethinkingCR 早就指出评论噪声大、跟代码变更错位；MelcotCR 用后续代码改动去识别哪些评论真的导致了修复——这个思路其实已经摸到门了；SWE-Review 是同一团队的前作，用"accept / request_changes 决策是否跟可执行测试的结果一致"来过滤轨迹，留下 8,914 条 SWE-Review-Traj，训出 8B 和 30B-A3B 的 reviewer。

问题就藏在这儿：**决策粒度太粗**。一份报告可能决策判对了（"要求修改"），但诊断指错了地方；也可能批准了一个其实藏着问题的 patch。你想想看，用这种信号筛训练数据，等于在教模型"结论对就行，理由随便"。这篇论文里 8k 规模的消融把这个差距量化了，我们后面看数。

所以真正的空位是：有没有一个能扩到十万级、又是 finding 粒度、还不依赖人工标注的验证信号？作者说有，就躺在 PR 历史里。

说实话，这个洞察本身不算石破天惊——用过 GitHub 的人都知道 review thread 里藏着"这条改了/这条不用管"。难的是把它变成可复现、可校验、能跑 55 万次的工程管线。

---

## 🏗️ 方法核心：两阶段，把时间线翻译成标签

![图2：数据构建管线](https://www.mulanai.com/fs/files/1203_62c41792_pipeline.jpg)

*图2：LegoReview 的两阶段管线。左侧 Task Construction：Merged PRs → PR Filtering（Defect Rules 要有 substantive review + follow-up activity；Clean Rules 要 ≥2 个非作者审批且无 change request）→ Candidate PRs → Snapshot Construction（merge-base + diff）、Reference Curation（提取并定优先级 → 追踪 PR 证据 → deterministic check）、Clean Confirmation（所有 finding 已解决 / 无 revert 与 issue）。右侧 Trajectory Generation & Verification：Teacher Rollout 走 Inspect→Reason→Check→Report，产出 F1/F2/F3 和 accept/reject；Verification 里 Finding 1 命中 supported 得 +Credit，Finding 2 命中 opposed 得 −Penalty，Finding 3 是 uncertain 计 Neutral，总分 ≥8/10 才保留；Clean Checks 要求接受变更且无 P0/P1 finding。*

### 一句话直觉

**把 PR 当成一段有结局的对话：评审者提了问题，作者随后的动作就是这个问题的标准答案。** 改了、点头认了、明确要求改 → supported；提的人自己撤了、作者或 maintainer 驳回且 PR 照常合并 → opposed；证据缺失或前后矛盾 → uncertain。有了这三类标签，就能给 teacher 生成的每条轨迹打分。

### 阶段一：造任务，而且得对齐快照

这里有个特别容易翻车的细节，我觉得是整篇论文最见工程功力的地方。

Defect task 用的是**第一次被 review 的那个版本**（first-reviewed diff），clean task 用**合并前最终批准的版本**。为什么？因为 finding 是绑在代码版本上的——评审者在 v1 上提的问题，到 v3 可能早就被改没了。如果拿最终版去配历史评论，标签全乱。

重建方式是取仓库的 merge-base commit，把该快照的 PR diff 以**未提交改动**的形式贴上去，环境只给一个 shell 和基础命令行工具，依赖和测试搭建交给 Agent 自己搞定。这个设计挺讨巧：不用给每个 PR 配一套历史环境，绕开了 SWE-bench 系最头疼的版本兼容问题。

参考 finding 由一个基于 GLM-5.3-Flash 的 curation agent 在一次会话里产出，干三件事：

- 把一条评论里混着的多个问题拆开，把跨 thread 的重复描述合并，每个独立问题留一条 finding；
- 读相关代码定优先级，P0 是合并就会炸（崩溃、数据损坏、安全漏洞、构建失败），P1 是合并前该修的实质问题（逻辑错、边界处理缺失、性能回退、API/设计错误），P2 是改进（命名、可读性、去重复），P3 是 nit 或个人偏好；
- 追踪结局并**引用证据**——后续回复里的原话、review decision、或者后来 commit diff 里具体增删的那一行。

然后是一个 deterministic checker 去核这些引用：消息覆盖、证据是否真存在、参与者角色对不对、事件顺序对不对、版本指派是不是指向一个真实存在的快照或 commit。过了这关，才按固定的证据映射表打标签。

这个"agent 自由抽取 + 确定性程序复核"的两段式，我是真的觉得比让模型自己打分稳得多。它把最容易幻觉的部分（有没有这条引用）交给了代码。映射规则也定得挺细：

```text
证据类别            →  标签
Acceptance          →  supported   作者/maintainer 明确接受或声明已处理
Change request      →  supported   原始 review 就带 request changes 状态
Fix                 →  supported   后续 commit / 快照 diff 实际修了，需引用版本+路径+增删行
Withdrawal          →  opposed     提出问题的人自己撤回
Rejection           →  opposed     作者/maintainer 明确驳回，且 PR 未做该改动就合并
Unclear             →  uncertain   证据缺失、冲突，或代码不可得

优先级规则：后发生的结局覆盖先发生的；多条并存时 Fix > Change request > Acceptance
```

还有个防污染的处理：后续快照才提出的问题，agent 要回头检查第一次被 review 的 diff，只有那个版本里**已经存在**的问题才进参考集；PR 之前就有的老问题单独标成 pre-existing。整个任务至少留一条 supported finding 才保留。

Clean 任务那边更保守。除了"所有 finding 都被修掉/撤回/驳回"，还要额外查合并后的 Issue 和 revert——只要有个 Issue 把具体缺陷关联到这个 PR，或者有 revert 落地，直接踢掉。这一步是在给"干净"这个标签兜底，挺必要的。

### 阶段二：生成轨迹，并按 finding 粒度打分

Teacher 是 OpenHands scaffold 里的 GLM-5.3-Flash，输入只有重建好的仓库快照 + PR 标题和描述。**历史讨论和参考 finding 都不给**——这条很关键，不然就是抄答案。它自己翻文件、搜仓库、跑命令，交出一份带 findings 和 review decision 的结构化报告，整条推理 + 工具交互 + 报告的轨迹都留下来。

Verifier 同样是 GLM-5.3-Flash，把报告里的 finding 跟参考集做语义匹配（允许措辞和修复方案不同）。计分规则我觉得是这套方法的灵魂：

- 命中的 supported **高优先级** finding → 加分；
- 报告里塞进了 opposed finding → 扣分；
- **没匹配上的 finding → 既不加分也不扣分**。

这一行不是偷懒，是逻辑上的诚实：PR 历史只能证明"被提出过的问题结局如何"，根本没覆盖"没被提出但确实存在的问题"。你要是对 unmatched 乱扣分，等于惩罚那些比人类评审者看得更全的报告。缺陷任务 score ≥ 8/10 保留；clean 任务要求报告接受变更、且不含 P0/P1 finding（低优先级反馈允许）。

给个直观的打分函数，别当公式看，就是个计分直觉：

$$S = \sum_{f \in \text{matched}} w_f \cdot \mathbb{1}[\text{supported} \land \text{P0/P1}] \;-\; \lambda \sum_{f \in \text{matched}} \mathbb{1}[\text{opposed}], \quad S \ge 8 \Rightarrow \text{keep}$$

`unmatched` 项压根不进这个式子。论文的审计数据后来证明这个决定是对的，我们下面看。

---

## 📊 数据盘点：55.6 万进，5.9 万出

![图3：数据漏斗](https://www.mulanai.com/fs/files/1203_4fb1a7cb_data_san.jpg)

*图3：从 556,054 个 merged PR 到 59,338 条 verified trajectory 的完整漏斗。第一刀按 review activity 不足砍掉 321,781 个，剩 234,273 个 candidate；再因证据不足 62,612 个、与 benchmark 仓库重叠 3,701 个，得到 167,960 个 review task；154,412 条 teacher 轨迹里 13,548 条格式无效，95,074 条没过验证，最终留 59,338 条。*

漏斗率算一下挺有意思：PR → task 大概 30%，trajectory → verified 大概 38%。两道关都不算特别狠，说明信号密度还行，不是从垃圾里淘金。

![图4：数据画像](https://www.mulanai.com/fs/files/1203_77d4dee8_dataset_.jpg)

*图4：数据集全貌。左：167,960 个 task 来自 12,891 个仓库，改动规模中位数 5 个文件 / 143 行，P90 是 14 个文件 / 632 行。中：558k 条参考 finding 的优先级 × 历史标签分布（supported 78.2%、opposed 7.4%、uncertain 14.4%），类别占比 Maintainability 25.4%、Correctness 22.4%、Design 20.3%、Documentation 14.9%、Testing 11.8%、Performance 3.0%、Security 0.8%、Style 0.7%。右：154,412 条轨迹的 verifier 分数分布（高分与 Clean 段明显堆积）、每份报告 finding 数（中位数 3）、token 长度 CDF（中位数 79k，P90 133k）。*

几个数值得停一下。141k defect + 27k clean，45,775 条 defect 轨迹 + 13,563 条 clean 轨迹。P0/P1 占 32.4%，P2/P3 占 67.6%——大部分人类评审意见其实是改进和 nit，这个分布挺真实。轨迹中位数 79k token、P90 133k，训练时上下文开到 192k（评估开 512k），长仓库上下文这块是硬需求。

### 信号到底干不干净？作者自己做了审计

这块我给加分，因为很多数据论文会跳过。

抽 100 个 defect PR，GPT-5.6-Sol 逐条核，人再复核每个判断并裁决有争议的。122 条 supported 高优先级 finding 里，99.2% 保住了原始主张，98.4% 标签跟 PR 历史一致，98.3% 确实适用于 teacher 看到的那个代码版本。技术成立率上，supported finding 91.2% 成立，supported 高优先级 94.9%，全部参考 finding 84.9%。

对比组才是关键：单独抽 100 条 **opposed** finding，31% 技术上其实成立，其中 27% 是 nit、4% 是真缺陷。supported 94.9% 对 opposed 31%，这个落差就是 PR 历史作为验证信号的全部说服力。

不过反过来看，这也暴露了边界：**5.1% 的 supported 高优先级 finding 技术上不成立，而 4% 的 opposed 其实是真缺陷**。把"被驳回"一律当 opposed 扣分，理论上会误伤一小撮正确的发现。作者在 Limitations 里也认了，说资源够的话可以让多个更强的模型对着代码复核参考集。这个坦诚我觉得比硬掰"我们的信号很干净"要舒服。

另一组审计验证 verifier 分数是否真的在挑好轨迹：Low（0–3 分）、Medium（4–7 分）、High（8–10 分）三档，对成立的高优先级 finding 的覆盖率分别是 5.9%、61.3%、100.0%，整体 69.1%。分数和覆盖率基本单调，筛选器确实在工作。还有个我挺喜欢的发现：34 份保留报告里 94 条 unmatched finding，90 条（95.7%）站得住脚——51 条实质缺陷 + 39 条有依据的改进，只有 4 条无效。"不扣分"这条规则保住了这批额外信息。

---

## 🧪 实验：数字能打，但要看清在哪张桌子上打的

### 评测设置

两个 benchmark。Martian Code Review Bench 是外部的，50 个 PR、5 个仓库、173 条人类评论，但**没有 clean task**。作者自己补了 LegoReview-Bench：75 个 task（64 defect + 11 clean）、46 个仓库、8 种语言、430 条 GT finding，GT 来自 GitHub 评论加上不看评论的独立复查（GPT-5.6-Sol、Claude Opus 5 出候选，GPT-6-Astra、Fable 5 复现复核，专家把 75 个 task 全审一遍），benchmark 仓库从训练池里排除。

训练配置全统一：Qwen3.5-35B-A3B-Base，full-parameter SFT，`qwen3_5_nothink` chat template，192k 上下文，global batch 64，lr $5\times10^{-5}$，cosine decay，warmup 0.1，weight decay 0.01，grad clip 1.0，bfloat16，3 个 epoch，seed 42。评估在 OpenHands 里跑，512k 上下文、500 步、180 分钟，每个模型每个 benchmark 跑 3 次，GPT-5.6-Sol 做 finding 级匹配。

指标是 finding 级 precision / recall / F1，加上 Clean Rate（clean task 上产出**不含高优先级误报**的合格报告的运行比例）：

$$F1 = \frac{2 \cdot P \cdot R}{P + R}$$

### 主实验：5.7 → 56.1

| Reviewer | LegoReview-Bench P | R | **F1** | Clean Rate | Martian F1 |
|---|---|---|---|---|---|
| Fable 5.1（闭源） | 61.7 | 75.9 | 68.1 | 90.9 | 45.2 |
| Opus 5（闭源） | 51.4 | 81.2 | 63.0 | 84.8 | 40.5 |
| GLM-5.3（闭源） | 64.1 | 72.6 | 68.1 | 90.9 | 47.4 |
| GLM-5.3-Flash（teacher） | 63.9 | 65.8 | 64.9 | 93.9 | 48.7 |
| DeepSeek-V4-Pro（闭源） | 68.1 | 56.1 | 61.5 | 84.8 | 51.7 |
| DeepSeek-V4-Flash（闭源） | 78.2 | 49.1 | 60.4 | 90.9 | 52.4 |
| Gemma 4-31B-it | 62.4 | 10.3 | 17.7 | 78.8 | 24.8 |
| Qwen3.5-35B-A3B（instruct） | 41.4 | 17.3 | 24.4 | 42.4 | 29.4 |
| Qwen3.5-35B-A3B-Base（base） | 23.5 | 3.3 | 5.7 | 3.0 | 3.2 |
| **LegoReview-35B-A3B（60k）** | **62.5** | **50.9** | **56.1** | **90.9** | **43.1** |

*表1：主实验结果（%，三次重复汇总）。LegoReview-35B-A3B 用 60k 条验证轨迹训练。粗体为约 30B 开源权重模型中的最佳。*

看到 5.7 → 56.1 我愣了一下，涨了 50.4 个点。但别急着激动，这里面有个解读角度得拧清楚：base 模型 F1 只有 5.7、Clean Rate 只有 3.0%，说明它几乎**不会乱报但是也几乎啥都找不出来**（recall 3.3%），而且 clean task 上狂刷高优先级误报。训练之后 precision 62.5、recall 50.9、Clean Rate 90.9，是把"识别缺陷"和"识别干净"两种能力一起装进去了。Clean Rate 从 3.0 到 90.9 这个跨度，其实比 F1 更能说明行为被重塑了。

不过说句公道话，跟闭源前沿比还有明显差距：LegoReview-Bench 上最好的闭源是 68.1，teacher 自己 64.9；Martian 上 DeepSeek-V4-Flash 52.4、teacher 48.7，学生是 43.1。作者也没遮掩，明确指出学生在 precision 上逼近 teacher（62.5 对 63.9）但 recall 差一大截（50.9 对 65.8），每个 defect task 平均找回 3.4 条 GT finding，teacher 是 4.4，任务平均有 6.7 条。**漏报，不是误报，才是剩下的主要瓶颈。**

还有一处我得挑一下：Clean Rate 90.9% 是在 11 个 clean task × 3 次运行上算的，样本很小，稳定性我没法不打个问号。论文自己也说 Martian 没有 clean task，所以这个指标只在自建 benchmark 上有。这不算硬伤，但把它跟"接近前沿水平"并列陈述时，读者心里得有个数。

### Scaling：1k 就能起飞，而且 60k 还没饱和

![图5：F1 随验证数据规模的增长](https://www.mulanai.com/fs/files/1203_7daaefa2_scaling.jpg)

*图5：左图 F1 在七个训练规模上持续上升——1k 43.1、2k 44.7、4k 48.5、8k 49.7、16k 52.9、32k 53.8、60k 56.1。右图 precision 从 54.2 升到 62.5，recall 从 35.8 升到 50.9（中间各点 37.7 / 42.8 / 43.6 / 47.6 / 48.4）。*

1k 条轨迹拿到 43.1，这个效率很扎眼。数据从 1k 到 60k 翻 60 倍，F1 只涨 13 个点，但**每一档都在涨**，16k→60k 还有 52.9→56.1。曲线没平，说明 60k 是预算上限而不是最优点。这跟 SWE-Lego、SWE-smith 那批"数据越多越好"的结论是同一个形状——验证信号一旦立住，scale 就成了一件相对机械的事。

precision 54.2→62.5、recall 35.8→50.9，两条一起走，但 recall 涨得更猛。作者说这补上了跟 teacher 之间大约一半的 recall 差距，跟上面那句"漏报是瓶颈"对得上。

### 消融：finding 级验证到底值多少

| 选择方式（8k 规模） | Precision | Recall | **F1** | Clean Rate |
|---|---|---|---|---|
| Random tasks | 54.2 | 38.1 | 44.8 | 87.9 |
| Curated tasks | 55.6 | 40.0 | 46.5 | 90.9 |
| Decision-level | 56.3 | 39.6 | 46.5 | 90.9 |
| Finding-level: Low | 54.7 | 37.8 | 44.7 | 90.9 |
| Finding-level: Medium | 55.4 | 41.9 | 47.7 | 90.9 |
| **Finding-level: High** | **57.7** | **43.6** | **49.7** | **90.9** |

*表2：任务筛选与轨迹筛选的消融（LegoReview-Bench，%，8k 训练规模）。任务筛选不叠轨迹筛选，轨迹筛选在 curated task 上做。*

这张表是整篇论文我最想让大家看的一张，因为它直接回应了开头的那个空位。

任务筛选值 1.7 个点（44.8→46.5）。轨迹筛选里，按 verifier 分数分档，Low 44.7 → Medium 47.7 → High 49.7，单调。**High 组比 decision-level 高 3.2 个点，precision 从 56.3 到 57.7，recall 从 39.6 到 43.6。**

回到前面埋的那条线：SWE-Review 用的正是"决策是否跟结果一致"这种 decision-level 验证。同一个团队隔了一代，把验证粒度从整体决策下沉到单条 finding，在 8k 固定预算下多拿 3.2 个点。作者的解释我也认——一份报告完全可以决策判对却漏掉实质缺陷，decision-level 没法区分这类"蒙对结论"的轨迹。这是**同一预算下靠数据选择拿到的净收益**，比单纯堆数据更值钱。

![图6：finding-level 与 decision-level 在不同规模下的对比](https://www.mulanai.com/fs/files/1203_c0b5422f_verifica.jpg)

*图6：左图 F1，实线 finding-level、虚线 decision-level，1k 时几乎重合（43.1 对 43.0），2k 44.7 对 44.3，4k 拉开到 48.5 对 45.3，8k 到 49.7 对 46.5。右图 precision 与 recall 的分档曲线同向。规模越大，粒度优势越明显。*

1k 时两种方法几乎打平，规模上去才拉开——这个细节有点意思。小数据下筛选空间本来就窄，粒度优势体现不出来；数据池大了，能不能精细区分轨迹质量才变成瓶颈。坦率的讲，这张图我没在正文找到对应的完整表格，数值是从图上读的，可能有一两个点的读数误差，但趋势是清楚的。

还有个我挺喜欢的消融：clean 轨迹配比。1k 训练里把 0% / 10% / 20% / 40% 的 defect 轨迹换成 clean 轨迹，Clean Rate 依次是 75.8% / 87.9% / 90.9% / 93.9%，F1 是 41.3 / 40.8 / **43.1** / 42.7。只掺 10% 就把误报压下 12.1 个点，20% 时 F1 还顺带到了峰值。所以默认配 20% clean 是有依据的，不是拍脑袋。这也顺手回答了一个工程问题：训练 reviewer 时别只喂有 bug 的样本，不然它会变成见谁都喊狼来了。

### 迁移到写代码：这块反而最让我意外

前面都是"训 reviewer 变强"，这段问的是：学评审能不能反过来把代码写得更好？

实验换了 base 模型到 Qwen3.6-27B，用 1k coding 轨迹、1k review 轨迹、以及两者混合分别训练，在 DeepSWE 和 SWE-bench Pro V2 Hard 上先生成 patch，再自评并修订。

| 训练数据 | SWE-bench Pro V2 Hard Score | 修订后 | DeepSWE Score | 修订后 |
|---|---|---|---|---|
| Base | 45.1 | 43.1 | 4.4 | 8.8 |
| Review only | 64.7 | 66.7 | 8.8 | 18.6 |
| Coding only | 62.8 | 64.7 | 26.5 | 26.5 |
| **Mix** | **70.6** | **74.5** | **31.9** | **34.5** |

*表3：联合训练结果（%，Qwen3.6-27B，先生成 patch 再自评修订）。*

Mixed 相对 coding-only，DeepSWE 初始分 26.5→31.9（涨 5.4 个点），自评修订后 34.5；SWE-bench Pro V2 Hard 62.8→70.6（涨 7.8 个点），修订后 74.5。注意 Base 那行：只训 review 的模型在这两个 coding benchmark 上分数很低（4.4 / 45.1，后者还比 base 45.1 差不多），说明评审训练本身不替代写代码训练，**必须混合**。这个对照做得挺干净。

更有意思的是行为分析，它试图解释"为什么初始实现就变好了"：

![图7：代码检查频率与补丁质量](https://www.mulanai.com/fs/files/1203_b66ca9d2_coding_b.jpg)

*图7：左图每 100 次工具调用里的 code checks——Base 10.4、Review 20.3（+9.9）、Coding 15.3、Mix 18.7（+3.4）。右图每个通过测试的 patch 中被报告出的缺陷数——Base 11.4、Review 6.7（−4.7）、Coding 7.3、Mix 5.4（−1.9）。*

Mixed 模型在写代码的**过程中**就多做了代码检查（18.7 对 15.3 每百次调用），写出来的、测试能过的 patch 里被检出的缺陷也更少（5.4 对 7.3）。这条因果链比单纯报分数有说服力：评审训练把"边写边查"的习惯内化了，不是只在收尾加了个裁判。附录里还有一组数据，High 分组训练的 reviewer 在访问到相关代码时把缺陷识别率从 42.0% 提到 50.5%，而代码访问率基本不变——也就是**看得一样多，但看懂的更多**。

不过我得给这段泼一点冷水。这里用的是 **1k** 轨迹、Qwen3.6-27B，跟主实验的 60k、Qwen3.5-35B-A3B-Base 完全是两套设置，两个结论不能拼成一条叙事线讲。迁移增益是真的，但它证明的是"少量评审数据就有正则化式的副作用"，不是"60k 评审训练能迁移"。作者 Limitations 里也只提了 one teacher / one scaffold / one base model 的泛化问题。这块我自己也还在琢磨，感觉更像是行为迁移而非能力迁移，可能我的理解有偏差。

---

## 💡 我的判断

**最值钱的一点，是把"验证"这件事的成本结构换了。**

过去做 Agent 训练数据，验证信号要么靠可执行测试（只覆盖能跑的任务），要么靠人标（贵、扩不动），要么靠一个更强的裁判模型打分（贵，还容易把裁判的偏好写进数据）。LegoReview 找了个第三类：找一种**人类已经免费产生、且天然带结局**的行为日志，把它翻译成标签。PR 历史的妙处在于它不需要额外标注动作——讨论、commit、approval、revert 本来就是开发流程的一部分。这套"从过程日志里挖隐式验证"的思路，往大了说能迁到很多开放输出任务上：设计评审、文档批注、issue triage，凡是"提了意见 + 后续有动作"的场景都有类似结构。

但剥离包装看，它到底新在哪？我列个账：

| 环节 | 前置工作 | LegoReview 的增量 |
|---|---|---|
| 用后续代码改动识别真能带来修复的评论 | MelcotCR 已做过 | 扩到 556k PR、快照对齐、确定性证据复核 |
| 用决策结果过滤评审轨迹 | SWE-Review（同团队） | 从 decision-level 下沉到 **finding-level**，8k 预算多 3.2 F1 |
| 测试驱动的可验证任务 scale | SWE-smith / SWE-Lego | 把"可执行测试"换成"PR 历史证据"，覆盖测试验不了的开放输出 |
| 长轨迹 SFT | 各家通用做法 | 无算法改动，full SFT，收益几乎全来自数据 |

所以结论我说得直一点：**这是一次数据管线层面的高质量工程整合，不是底层算法突破**。没有新 loss、新架构、新 RL 算法，收益的绝大部分来自"信号从哪来"和"筛得多细"。这不影响它的价值——对做训练数据的团队，这类论文往往比一篇新算法更可直接抄作业。

几个我觉得该保持警惕的地方，攒一起说：

**自评闭环的同源性。** teacher、verifier、curation agent 全是 GLM-5.3-Flash。同一个模型既产出参考 finding、又判定轨迹该不该留，很容易把自家偏好固化进训练数据。审计用 GPT-5.6-Sol + 人工算是缓解，但论文没做"换个 verifier 家族结果会不会变"的消融，Limitations 里也只笼统提了一句 one teacher。说实话这块我觉得是最大的未验证风险。

**信号噪声是已知的、没被消掉的。** 5.1% 的 supported 高优先级 finding 技术上不成立，opposed 里 4% 是真缺陷。把"被驳回"一律当负例扣分会误伤；unmatched 不扣分保住了额外信息，但同时也放进来一些没被验证的内容。作者选择诚实标注而非硬修，态度我认可，但这是数据里客观存在的下限。

**主结论在自建 benchmark 上。** LegoReview-Bench 是作者自己造的，虽然做了仓库排除、多模型复现、专家全审，流程比很多同类工作扎实，5.7→56.1 这条最亮的曲线毕竟长在自家地里。外部 Martian 上 43.1，跟闭源前沿 52.4 还有 9 个点的距离。两个 benchmark 别混着读。

**Clean Rate 的样本量。** 11 个 clean task，三次运行，90.9% 这个数的置信区间不会窄。

还有个更根本的追问，论文没碰：PR 历史反映的是**人类评审者当时看到了什么**。一个只会复现人类评审者关注点的 reviewer，天花板是不是就被历史评论覆盖的那一小块锁死了？论文里 95.7% 的 unmatched finding 都站得住，说明 teacher 已经在超越参考集了，但训练目标（找回 supported finding）仍然把"人类提过的问题"当成金标准。想让 reviewer 真正发现人类没发现的问题，验证信号迟早得跳出 PR 历史。

---

## 🔧 工程启发

如果你在做 Agent 训练数据，这篇能直接搬走的东西：

- **先找行为日志，再想裁判模型。** 你们的流程里有没有"提出 → 处理 → 结局"三段齐全的记录？有的话，验证信号可能已经免费躺在那儿了，不必先训一个 reward model。
- **快照对齐是硬前提。** 开放输出的标签几乎都绑在某个版本上。用最终版配早期评论，标签一定脏。宁可在数据构建上多花力气，也别指望模型自己纠错。
- **自由抽取 + 确定性复核** 两段式。让模型干它擅长的语义活，把"引用是否真实存在""事件顺序对不对"这类可判定问题交给代码。
- **粒度下沉到最小可验证单元。** 一个报告判对错太粗，一条 finding 判对错才筛得出好轨迹。固定预算下这 3.2 个点比多堆几倍数据划算。
- **别只喂正例。** 20% 的 clean 样本把 Clean Rate 从 75.8% 抬到 90.9%，F1 还顺带最好。这个配方在别的"判断有没有问题"任务上大概率也管用。
- **给"未被验证"留一个中性档。** uncertain 不加分不扣分、unmatched 不罚，这种克制反而保住了数据里超出参考集的信息。

写到这儿我挺想看看下一版会怎么做：换个 teacher 和 verifier 家族、把 60k 再往上推、或者把验证信号从 PR 历史扩到别的日志。曲线 60k 还没平，故事明显没讲完。

但还有一个更本质的问题悬着——当 Agent 自己写的代码占了软件的大头，PR 历史这套"人类评审过"的信号会不会慢慢枯竭？到那时候，谁来给评审者打分？这篇论文没回答，我猜接下来一两年会有一堆人抢着答。

---

**参考与延伸**

- LegoReview 原文：https://arxiv.org/abs/2612.00862
- SWE-Review: Closing the Loop on Issue Resolution with Agentic Code Review（同团队前作，decision-level verification）
- SWE-smith: Scaling Data for Software Engineering Agents（一个仓库一套环境批量造任务）
- SWE-Lego（真实 + 合成混合数据、测试驱动验证、步骤级错误掩码）
- Martian Code Review Bench（外部评审 benchmark）

*觉得有启发的话，欢迎点赞、在看、转发。跟进最新AI前沿，关注我*
