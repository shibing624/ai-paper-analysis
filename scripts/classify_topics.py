"""用 Hunyuan LLM 把每篇论文解读分到固定 taxonomy 中的一个主题。

输出：scripts/topics.json，结构：
  {
    "202604/20260401_xxx.md": {
      "topic": "Agent 智能体",
      "hash": "<sha1 of head>"
    },
    ...
  }

设计：
- taxonomy 固定 10 个，prompt 里强约束 single-label，避免漂移
- 取每篇前 ~600 字（跳过 H1 标题行）作为分类依据，正文开头通常是摘要/导语，信号最强
- 用 head 的 sha1 做增量缓存：head 没变就跳过 LLM，重跑零成本
- 异步并发 10，174 篇约 1-2 分钟
- LLM 解析失败或返回非法标签 → 落 "其他"，不抛异常（外部 I/O 容错）

调用：
  python scripts/classify_topics.py                          # 增量
  python scripts/classify_topics.py --force                  # 全量重跑
  python scripts/classify_topics.py --since 20260629         # 只重跑该日期及之后的文章
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = ROOT / "scripts" / "topics.json"
MONTH_RE = re.compile(r"^\d{6}$")


def discover_month_dirs(root: Path) -> list[str]:
    """扫描 root 下所有形如 YYYYMM 的目录名（按时间正序）。"""
    return sorted(d.name for d in root.iterdir() if d.is_dir() and MONTH_RE.fullmatch(d.name))

TAXONOMY = [
    "RSI 与智能体自进化",
    "Agent 技能与工具调用",
    "多智能体协同",
    "搜索与深度研究 Agent",
    "智能体环境与轨迹合成",
    "GUI 与多模态智能体",
    "智能体架构与控制",
    "工程实践与 Coding Agent",
    "记忆系统",
    "强化学习",
    "推理与思维链",
    "RAG 检索增强",
    "评估与基准",
    "模型架构与训练",
    "AI 科研",
    "其他",
]

HEAD_CHARS = 800
CONCURRENCY = 3
MODEL = "hy4"

def load_api_key() -> str:
    """优先环境变量，缺失时回落到本机明文凭据文件 ~/.hunyuan_api_key。

    自动化 shell 常为非交互 zsh（不加载 ~/.zshrc），仅靠环境变量会间歇性失败。
    凭据文件只存本机 home，绝不写入本仓库源码——该仓库公开，会被 push。
    """
    key = os.environ.get("HUNYUAN_API_KEY", "").strip()
    if key:
        return key
    key_file = Path.home() / ".hunyuan_api_key"
    if key_file.exists():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            return key
    sys.exit("[classify] 缺少 HUNYUAN_API_KEY，且 ~/.hunyuan_api_key 不存在")


API_KEY = load_api_key()

client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="http://api.taiji.woa.com/openapi/v2",
)

SYSTEM_PROMPT = f"""你是一个论文分类助手。给定一篇 AI 论文中文解读的开头片段，从下面 {len(TAXONOMY)} 个主题中**选且只选一个**最贴切的：

{chr(10).join(f"- {t}" for t in TAXONOMY)}

【关于"评估与基准"的判断规则——非常重要，先看这里】
"评估与基准" 仅适用于"**核心贡献是产出新 benchmark / 评测数据集 / 评测方法本身**"的论文，不要把"包含评估实验的训练/Agent/RAG 论文"误分进来。

**强信号（命中即倾向 评估与基准）**：
- 项目英文名以 Bench/Benchmark/Eval/Arena/Leaderboard 结尾或为独立词（例如 ADBench、ClawEval、AgentSearchBench、HybridRAG-Bench）
- 标题/摘要明确说"我们提出/构建了一个 XX 基准/评测/数据集来评估……"

**反信号（即使含评估字样也不要分到评估与基准）**：
- 论文核心是训练方法/RL/数据合成/Agent 框架，只是顺带做了 benchmark 实验 → 按其核心贡献分类
  - 例：CoVe（约束引导验证训练工具使用智能体）→ Agent 技能与工具调用
  - 例：Composer2（编程 Agent 模型训练）→ 工程实践与 Coding Agent
  - 例：TREX（Agent 驱动的微调自动化）→ 智能体架构与控制
  - 例：GraSP（图结构技能编排）→ Agent 技能与工具调用
- 名称里仅出现 Eval/Evaluation 作动词（"用 X 评估 Y"）而项目本身不是评测套件 → 不分到评估与基准
- 标题含"评估"但讲的是分析/局限性/理论 → 看它分析的是什么主题，按主题归类

【Agent 细类边界规则——非常重要】
原「Agent 智能体」已拆分为以下 7 个细类，请按论文**最核心机制**精确落位：
1. "RSI 与智能体自进化"：递归自我改进（RSI）、Harness/脚手架/工作流/Prompt 自主演化、测试时自进化闭环、自更新门禁与回滚治理、Agent 协同自进化（如 RSIAgent、ModularRSI、HarnessRSI、DarwinX、GEPA、MetaClaw、EGE、VaG、AeroRSI 等）
2. "Agent 技能与工具调用"：Agent 技能（Skill）发现/抽取/生命周期/图谱编排/路由/内化、工具检索与工具协议调用（MCP/Tool Use）、工具调用防幻觉与增量接新工具（如 SkillOrchestra、Skill0、SLIM、ToolR0、System1Agents、COTEX、DemystifySkills 等）
3. "多智能体协同"：多智能体系统（MAS）协作架构、编排拓扑与协议、共享工作区并发协作、博弈与集体智能（如 AgentScope、Agent_Teams、DynaFlow、Agensh、AgentRoom、Agora、CdSep、MoModels 等）
4. "搜索与深度研究 Agent"：自主多跳网页/文献搜索、Deep Research 智能体、搜索轨迹优化/观测掩码/稀疏阅读与预算控制（如 Search-R1、REDSearcher、OpenSeeker、DR-Venus、Iris、SparseRead、Bathys 等）
5. "智能体环境与轨迹合成"：智能体世界模型、可执行环境/终端沙箱自动构建、从轨迹或文件逆向合成任务、Agent 训练数据合成与轨迹蒸馏（OPD/DAgger/SFT 数据管线，如 Agent_World_Model、CLIUniverse、RST、TerminalUniverse、CrossEnv、ReOPD、SelectiveOPD 等）
6. "GUI 与多模态智能体"：OS/桌面/手机 GUI 操作、浏览器交互智能体、全双工语音智能体、具身/机器人控制智能体（如 Voyager、CarePilot、FocusGUI、StateAct、Duopra、HeartbeatThinking、HexaShell 等；纯 GUI 评测基准归"评估与基准"）
7. "智能体架构与控制"：通用单智能体规划与执行、工作流/Cron/子代理编排、上下文管理与压缩控制、显式信念状态、早停与失败归因调试（如 Plan-and-Act、OpenClaw、SelfCompact、AgentSwing、PoS、AnyS1、AgentDebugX 等）

其他主题边界：
8. "工程实践与 Coding Agent"：编程智能体（SWE/IDE/Claude Code 源码精读与工程实践、代码仓库级定位/修复/重构；注意：通用 Harness 自进化归"RSI 与智能体自进化"，非 Coding 专属）
9. "记忆系统"：长程记忆架构、memory bank、知识图谱记忆、记忆写入/压缩/遗忘/检索（注：Skill 技能库相关已拆入"Agent 技能与工具调用"）
10. "强化学习"：核心贡献是 RL/RLHF/RLVR/DPO/PPO/GRPO 等强化学习算法、奖励塑形、信用分配、策略优化本身（若核心是搜索 Agent/RSI/技能，优先归对应 Agent 细类）
11. "推理与思维链"：CoT、隐空间推理、Test-time Compute/Scaling、Self-reflection、Reasoning Model 推理机制本身
12. "RAG 检索增强"：检索器、向量/图谱/多向量检索、索引压缩、KV-cache RAG 加速、RAG 幻觉缓解与证据装配（多跳自主 Deep Research 归"搜索与深度研究 Agent"）
13. "评估与基准"：新 benchmark、评测数据集、评测方法/Judge 框架本身（参考上面优先级规则）
14. "模型架构与训练"：新模型权重、注意力/架构变体、流式/时序架构、PEFT、量化、预训练/SFT/知识蒸馏/推理系统优化
15. "AI 科研"：自主科学发现、AI Scientist、自动科研/文献综述/实验发现闭环（面向科学研究场景）
16. "其他"：实在不属于上述任何一类

输出：**只输出主题名本身**（如 "RSI 与智能体自进化"），不要解释、不要加标点、不要输出别的。"""


def read_head(md_path: Path, n_chars: int = HEAD_CHARS) -> str:
    """读文件，保留首个 H1 标题行与后续正文前 n_chars 字符。"""
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = ""
    skip = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("# "):
            title = line.strip()
            skip = i + 1
            break
    body = "\n".join(lines[skip:]).strip()
    if title:
        return f"{title}\n\n{body[:n_chars]}"
    return body[:n_chars]


def head_hash(head: str) -> str:
    return hashlib.sha1(head.encode("utf-8")).hexdigest()[:12]


async def classify_one(relpath: str, head: str, sem: asyncio.Semaphore) -> tuple[str, str, bool]:
    """返回 (relpath, topic, ok)。ok=False 表示 LLM 调用失败（如 429），调用方应保留旧 cache。
    ok=True 时 topic 为最终分类（含 "其他" 当 LLM 返回未知标签的容错情形）。"""
    max_retries = 6
    backoff = 4.0
    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": head},
                    ],
                    stream=False,
                    temperature=0.0,
                    max_tokens=50,
                    # 显式关闭思考模式（hy4/hy3 默认开思考时输出走 reasoning_content 会被 max_tokens 截断）
                    reasoning_effort="none",
                )
                raw = (resp.choices[0].message.content or "").strip()
                for t in TAXONOMY:
                    if raw == t:
                        return relpath, t, True
                for t in TAXONOMY:
                    if t in raw:
                        return relpath, t, True
                print(f"[warn] {relpath}: LLM 返回未知标签 {raw!r}, 落 '其他'", file=sys.stderr)
                return relpath, "其他", True
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    await asyncio.sleep(backoff)
                    backoff *= 2
                    continue
                print(f"[warn] {relpath}: LLM 调用失败 {e}, 保留旧分类", file=sys.stderr)
                return relpath, "其他", False
        return relpath, "其他", False


async def main_async(force: bool, since: str | None) -> None:
    cache: dict = {}
    if CACHE_FILE.exists() and not force:
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))

    # todo: (relpath, head, old_cache_entry)。old 为调用前的缓存条目，失败时回滚
    todo: list[tuple[str, str, dict | None]] = []
    skipped = 0
    month_dirs = discover_month_dirs(ROOT)
    print(f"[classify] 扫描到月份目录：{', '.join(month_dirs) or '(空)'}")
    if since:
        print(f"[classify] --since={since}：只重跑文件名前 8 位日期 >= {since} 的文章")
    for month in month_dirs:
        d = ROOT / month
        for md in sorted(d.glob("*.md")):
            relpath = f"{month}/{md.name}"
            # --since 过滤：按文件名前 8 位日期判断
            if since:
                date_prefix = md.name[:8]
                if not re.match(r"^\d{8}$", date_prefix) or date_prefix < since:
                    skipped += 1
                    continue
            head = read_head(md)
            h = head_hash(head)
            cached = cache.get(relpath)
            # --since 命中时强制重跑（忽略 hash 缓存）
            if cached and cached.get("hash") == h and not force and not since:
                skipped += 1
                continue
            todo.append((relpath, head, cached))
            cache[relpath] = {"topic": cached["topic"] if cached else None, "hash": h}

    print(f"[classify] 待分类 {len(todo)} 篇，命中缓存 {skipped} 篇")
    if not todo:
        print("[classify] 无新内容，无需调 LLM")
        return

    sem = asyncio.Semaphore(CONCURRENCY)
    item_map = {rp: old for rp, _, old in todo}
    tasks = [asyncio.create_task(classify_one(rp, head, sem)) for rp, head, _ in todo]
    done = 0
    results: list[tuple[str, str, bool]] = []
    for fut in asyncio.as_completed(tasks):
        res = await fut
        results.append(res)
        done += 1
        if done % 100 == 0 or done == len(tasks):
            print(f"[classify] 进度 {done}/{len(tasks)}", flush=True)

    for relpath, topic, ok in results:
        old = item_map[relpath]
        if not ok:
            # LLM 调用失败：保留旧 topic 供展示，但清空 hash，下次增量运行会自动重试
            cache[relpath] = {"topic": old["topic"] if old else None, "hash": ""}
            continue
        cache[relpath]["topic"] = topic

    CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    counts: dict[str, int] = {}
    for v in cache.values():
        counts[v["topic"]] = counts.get(v["topic"], 0) + 1
    print(f"[classify] 完成，写入 {CACHE_FILE.relative_to(ROOT)}")
    for t in TAXONOMY:
        if counts.get(t):
            print(f"  {t:30s} {counts[t]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="忽略缓存，全量重新分类")
    p.add_argument("--since", type=str, default=None,
                   help="只重跑文件名前 8 位日期 >= 该值的文章，如 --since 20260629")
    args = p.parse_args()
    asyncio.run(main_async(force=args.force, since=args.since))


if __name__ == "__main__":
    main()
