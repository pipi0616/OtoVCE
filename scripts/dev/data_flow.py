"""
scripts/dev/data_flow.py — 扫描所有 .py 的 IO 关系,生成 DATA_FLOW.md

跑法:
  python scripts/dev/data_flow.py

输出:
  ./DATA_FLOW.md  (覆盖式更新)

逻辑:
  1. grep src/, scripts/ 下所有 .py 的 read_parquet / to_parquet / read_csv / to_csv
  2. 对变量名引用 (out_path 等),在同文件里反查赋值,提取实际路径字面量
  3. 按目录分组 (production / baseline / experiment / audit)
  4. 检查 cache 里实际存在的文件,标注"已归档 / 不存在"
  5. 输出 markdown
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
ARCHIVE = ROOT / "data" / "cache" / "archive"


# 第一步:抓 read_*/to_* 调用里的所有 token
# 三种 form: "字符串字面量" | CACHE / "X" 这种 path-builder | 变量名
CALL_PAT = re.compile(
    r'(\.to_parquet|read_parquet|\.to_csv|read_csv)\(\s*'
    r'(?:'
        r'[fr]?["\']([^"\']+)["\']'                     # 1: 字面量
        r'|'
        r'(CACHE\s*/\s*[^,)]+?)(?=[,)])'                # 2: CACHE / X
        r'|'
        r'([a-zA-Z_][a-zA-Z_0-9]*)\)'                   # 3: 单变量
    r')'
)

# 抓变量赋值的字面量 (优先匹配 CACHE / "X" 或纯字面量)
def find_var_assignment(text: str, var: str) -> str | None:
    """在 text 里找形如 `var = ...` 的赋值,返回 RHS 字面量化字符串。"""
    pat = re.compile(rf'\b{re.escape(var)}\s*=\s*(.+)')
    candidates = []
    for m in pat.finditer(text):
        rhs = m.group(1).split("\n")[0].strip()
        # 切掉行尾注释
        if "#" in rhs:
            rhs = rhs[:rhs.index("#")].strip()
        if rhs.endswith(","): rhs = rhs[:-1].strip()
        candidates.append(rhs)
    if not candidates:
        return None
    # 优先取第一个明确的 (含 CACHE / 或 双引号)
    for c in candidates:
        if "CACHE" in c or '"' in c or "'" in c:
            return c
    return candidates[0]


def simplify(token: str, file_text: str) -> tuple[str, str]:
    """把 token 简化成可读路径。返回 (display_path, kind) 其中 kind ∈ {literal, cache_expr, var_resolved, var_unknown}。"""
    token = token.strip()
    # 1. 已经是字面量
    if token.startswith(("CACHE",)) is False and ("/" in token or token.endswith((".parquet", ".csv"))):
        return _strip_path(token), "literal"

    # 2. CACHE / X
    if token.startswith("CACHE"):
        return _strip_cache_expr(token), "cache_expr"

    # 3. 变量 — 反查赋值
    rhs = find_var_assignment(file_text, token)
    if rhs:
        # 递归解析 RHS
        if "CACHE" in rhs:
            return _strip_cache_expr(rhs), "var_resolved"
        # 看是不是字符串字面量
        m = re.search(r'["\']([^"\']+\.(?:parquet|csv))["\']', rhs)
        if m:
            return m.group(1), "var_resolved"
        # 看是不是 .with_name() 这种 method chain (常见于 agent_run + sidecar)
        m = re.search(r'with_name\([^)]*"([^"]+)"', rhs)
        if m:
            return f"<sidecar>{m.group(1)}", "var_resolved"
        return f"{token} = {rhs[:60]}", "var_unknown"
    return token, "var_unknown"


def _strip_cache_expr(s: str) -> str:
    """把 CACHE / "X" 或 CACHE / f"X.parquet" 简化成 X.parquet"""
    s = re.sub(r'^CACHE\s*/\s*', '', s)
    # 多个 / 拼接的情况
    parts = re.split(r'\s*/\s*', s)
    cleaned = []
    for p in parts:
        m = re.match(r'^[fr]?["\']([^"\']+)["\']$', p.strip())
        if m:
            cleaned.append(m.group(1))
        else:
            cleaned.append(p.strip())
    return "/".join(cleaned)


def _strip_path(s: str) -> str:
    s = s.strip().strip(",").strip()
    s = re.sub(r'^[fr]?["\']', '', s)
    s = re.sub(r'["\']$', '', s)
    return s


def grep_file(p: Path) -> tuple[list[str], list[str]]:
    try:
        text = p.read_text()
    except Exception:
        return [], []
    reads, writes = [], []
    for m in CALL_PAT.finditer(text):
        kind = m.group(1)
        token = next((g for g in m.groups()[1:] if g), "")
        if not token: continue
        path, _ = simplify(token, text)
        is_csv = "csv" in kind
        prefix = "[csv] " if is_csv else ""
        if "to_" in kind:
            writes.append(prefix + path)
        else:
            reads.append(prefix + path)
    return list(dict.fromkeys(reads)), list(dict.fromkeys(writes))


def categorize(p: Path) -> str:
    parts = p.parts
    if "scripts" in parts:
        if "experiments" in parts: return "experiments"
        if "baselines" in parts:   return "baselines"
        if "audits" in parts:      return "audits"
        if "dev" in parts:         return "dev"
        name = p.name
        if name.startswith(("01_", "02_", "03_", "04_")):
            return "production"
        return "scripts_other"
    if "src" in parts:
        sub = p.relative_to(ROOT / "src").parts[0]
        return f"src/{sub}"
    return "other"


def step_label(p: Path) -> str:
    name = p.name
    if name == "01_enrich.py":      return "Step 1 — 富化"
    if name == "02_merge.py":       return "Step 2 — 合并"
    if name == "03_run.sh":         return "Step 3 — 跑规则+LLM"
    if name == "run_agent_full.py": return "Step 3 实际入口 (被 03_run.sh 调用)"
    if name == "04_aggregate.py":   return "Step 4 — 重聚合"
    return ""


def cache_status(filename: str) -> str:
    if "<" in filename or "{" in filename or filename.startswith("<sidecar>"):
        return "🔧 模板"
    if " = " in filename:
        return "❓ 未解析"
    # 纯变量名 (无 / 无 . 无扩展名),很可能是 for 循环变量 / 函数参数
    if "/" not in filename and "." not in filename and not filename.startswith("[csv]"):
        return "🔄 动态"
    base = Path(filename.replace("[csv] ", "")).name
    if (CACHE / base).exists():
        return "✓"
    if (ARCHIVE / base).exists():
        return "📦 归档"
    if filename.startswith("/tmp/") or "[csv] /tmp" in filename:
        return "🗑 /tmp"
    if filename.startswith("data/raw/"):
        return "🗂 raw"
    if filename.endswith(".csv") or "[csv]" in filename:
        return "📄 csv"
    return "❓ 不存在"


def main():
    targets = [ROOT / "src", ROOT / "scripts"]
    results = []
    for tgt in targets:
        for p in sorted(tgt.rglob("*.py")):
            if "__pycache__" in str(p): continue
            if "_archive" in str(p): continue
            if p.name == "data_flow.py": continue
            reads, writes = grep_file(p)
            if reads or writes:
                results.append((p, reads, writes))

    groups: dict[str, list] = {}
    for p, r, w in results:
        groups.setdefault(categorize(p), []).append((p, r, w))

    out = []
    out.append("# DATA_FLOW.md — 数据流自动扫描")
    out.append("")
    out.append("> **生成**: `python scripts/dev/data_flow.py` (改完代码跑一下,确认数据流没断)")
    out.append("> **图例**: ✓ 在 cache · 📦 已归档 · 🔧 模板 · 🔄 动态变量 · 🗑 /tmp · 📄 普通 csv · ❓ 不存在")
    out.append("")
    out.append("---")
    out.append("")

    order = ["production", "src/scoring", "src/io", "src/rules", "src/agent",
             "baselines", "experiments", "audits", "scripts_other", "dev",
             "src/figures", "other"]
    titles = {
        "production":    "## 主链 (Production Pipeline)",
        "src/scoring":   "## src/scoring/ — Step 3 实际入口",
        "src/io":        "## src/io/ — Step 1 内部模块",
        "src/rules":     "## src/rules/ — 规则引擎",
        "src/agent":     "## src/agent/ — LLM 评估层",
        "baselines":     "## scripts/baselines/ — 对照实验",
        "experiments":   "## scripts/experiments/ — 附录实验",
        "audits":        "## scripts/audits/ — 一次性 audit",
        "src/figures":   "## src/figures/ — 画图(已归档)",
        "scripts_other": "## scripts/ 其他",
        "dev":           "## scripts/dev/ — 开发工具",
        "other":         "## 其他",
    }

    issues = []

    for cat in order:
        if cat not in groups: continue
        out.append(titles.get(cat, f"## {cat}"))
        out.append("")
        for p, reads, writes in groups[cat]:
            label = step_label(p)
            tag = f"  **[{label}]**" if label else ""
            rel = p.relative_to(ROOT)
            out.append(f"### `{rel}`{tag}")
            out.append("")
            if reads:
                out.append("**读**:")
                for r in reads:
                    status = cache_status(r)
                    out.append(f"- {status}  `{r}`")
                    if "📦" in status or ("❓" in status and "未解析" not in status):
                        issues.append((str(rel), r, status))
                out.append("")
            if writes:
                out.append("**写**:")
                for w in writes:
                    status = cache_status(w)
                    out.append(f"- {status}  `{w}`")
                out.append("")
        out.append("")

    if issues:
        out.append("---")
        out.append("")
        out.append(f"## ⚠️  发现 {len(issues)} 个引用问题")
        out.append("")
        out.append("以下脚本在读已归档或不存在的文件,跑起来会报错:")
        out.append("")
        for src, target, status in issues:
            out.append(f"- {status}  `{src}` 读 `{target}`")
        out.append("")

    target = ROOT / "DATA_FLOW.md"
    target.write_text("\n".join(out))
    print(f"✓ 已生成 {target}")
    print(f"  扫描 {len(results)} 个脚本,发现 {len(issues)} 个引用问题")


if __name__ == "__main__":
    main()
