"""
step1_enrich/utils.py — Step 1 共享工具

提供:
  - load_config()         加载 step1_enrich/config.yaml
  - get_logger()          统一 logger
  - require_input()       依赖检查 (跑 step N 前 assert step N-1 输出存在)
  - parse_pos_from_pc()   蛋白记号 → AA 位置 (Leu548Ter → 548)
  - infer_consequence()   蛋白记号 → 变体类型 (missense / nonsense / fs / ...)
  - AA_3TO1               三字母 → 单字母氨基酸映射
"""
from __future__ import annotations

import logging
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict[str, Any]:
    """加载 step1_enrich/config.yaml,缓存结果(后续调用直接返回)。"""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(f"config 文件不存在: {cfg_path}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    # 把 paths 转成 Path 对象方便用
    cfg["paths"] = {k: Path(v) for k, v in cfg["paths"].items()}
    return cfg


def get_logger(name: str = "enrich") -> logging.Logger:
    """统一 logger。第一次调用时初始化全局格式。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        cfg = load_config()
        log_cfg = cfg.get("logging", {})
        level = getattr(logging, log_cfg.get("level", "INFO").upper())
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(log_cfg.get(
                "format",
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def require_input(path: Path, hint: str = "") -> None:
    """跑某 step 前 assert 上一步输出存在。失败时给清晰提示。"""
    if not Path(path).exists():
        msg = f"前置文件不存在: {path}"
        if hint:
            msg += f"\n  提示: {hint}"
        raise FileNotFoundError(msg)


def parse_pos_from_pc(pc: str) -> int | None:
    """从蛋白记号抽取位置: 'Leu548Ter' → 548, 'Ser28Gly' → 28."""
    if not isinstance(pc, str):
        return None
    m = re.match(r"^[A-Za-z]{3}(\d+)[A-Za-z\*=]+", pc)
    return int(m.group(1)) if m else None


def parse_pos_fallback(p: Any) -> int | None:
    """从 protein_pos 字段抽取位置(可能是 '547' 或 '547-548' 范围)。"""
    s = str(p).strip()
    if not s:
        return None
    if "-" in s:
        s = s.split("-")[-1].strip()
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None


def extract_protein_change(hgvs_p: str) -> str | None:
    """'NP_001186883.1:p.Val370Ala' → 'Val370Ala'."""
    if not isinstance(hgvs_p, str):
        return None
    m = re.search(r":p\.([A-Za-z0-9=*]+)", hgvs_p)
    return m.group(1) if m else None


def infer_consequence(pc: Any) -> str:
    """从蛋白记号推断变体类型。

    返回类别(优先级从高到低):
      frameshift          有 'fs'
      stop_loss           开头是 'Ter<digit>' 后接非 Ter/* 字符(终止子被替换)
      nonsense            'Ter' 或 '*' 出现(且不是 stop_loss)
      start_loss          'Met1' 后接非数字字符
      inframe_deletion    含 'del' 但不含 'fs','ins','delins'
      inframe_insertion   含 'ins' 或 'delins' 但不含 'fs'
      synonymous          含 '='
      missense            其他
    """
    pc = str(pc) if pc else ""
    # Frameshift takes priority — has 'fs' marker
    if "fs" in pc:
        return "frameshift"
    # Stop-loss: original residue is Ter; replaced by another. Pattern
    # like "Ter100Argext*?" or "*123Tyr" or "Ter50Glnext*15".
    # Heuristic: starts with "Ter" followed by digit then non-Ter alpha.
    import re
    if re.match(r"^Ter\d+[A-Z][a-z]{2}", pc) or re.match(r"^\*\d+[A-Z]", pc):
        return "stop_loss"
    # Nonsense: Ter or * appears anywhere (and not stop_loss)
    if "Ter" in pc or "*" in pc:
        return "nonsense"
    # Start-loss: Met1 + non-digit (e.g. "Met1?" or "Met1Val")
    if pc.startswith("Met1") and len(pc) > 4 and not pc[4].isdigit():
        return "start_loss"
    # In-frame insertions / delins (check before pure del because delins has both)
    if "ins" in pc or "delins" in pc:
        return "inframe_insertion"
    # In-frame deletion (no fs, no ins)
    if "del" in pc:
        return "inframe_deletion"
    if "=" in pc:
        return "synonymous"
    return "missense"


# 三字母 → 单字母氨基酸映射 (myvariant.info 用单字母)
AA_3TO1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}


# P/LP 字符串匹配器(用于 PS1/PM5)
P_LP_REGEX = re.compile(
    r"^(Pathogenic|Likely pathogenic|Pathogenic/Likely pathogenic)"
    r"(\b|[,;/]|$)",
    flags=re.IGNORECASE,
)
_LOW_CONF_REGEX = re.compile(r"Conflicting|Uncertain", flags=re.IGNORECASE)
_NON_MISSENSE_RE = re.compile(r"(Ter|\*|fs|del|ins|dup|\?)", flags=re.IGNORECASE)


def is_plp_string(s: Any) -> bool:
    """ClinVar ClinicalSignificance 是否算 P/LP。"""
    if not isinstance(s, str):
        return False
    if _LOW_CONF_REGEX.search(s):
        return False
    return bool(P_LP_REGEX.match(s.strip()))


def is_missense_pc(pc: Any) -> bool:
    """判断是否是 missense 蛋白记号(用于 PS1/PM5 reference 过滤)。"""
    if not isinstance(pc, str) or not pc.strip():
        return False
    return not _NON_MISSENSE_RE.search(pc)


def banner(log: logging.Logger, title: str) -> None:
    """打印一个清晰的 step 分割线。"""
    log.info("=" * 70)
    log.info(f"  {title}")
    log.info("=" * 70)
