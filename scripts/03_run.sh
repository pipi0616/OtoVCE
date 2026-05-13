#!/usr/bin/env bash
# scripts/03_run.sh — Step 3: 跑规则 + LLM 评论文 (overnight 批跑)
#
# INPUT (per split):
#   data/cache/enriched_<split>_with_hhl_and_clean_predictors.parquet
#
# OUTPUT (per split):
#   data/cache/agent_run_<split>_<N>.parquet
#   ↑ 这是 Step 4 (04_aggregate.py) 的输入
#
# 跑法:
#   bash scripts/03_run.sh
#   N_WORKERS=8 bash scripts/03_run.sh
#
# 实际入口:
#   python -m src.scoring.run_agent_full <split> <N>
#   ↑ 这个 sh 就是按三个 split 调用上面这条命令
#
# 依赖:
#   DEEPSEEK_API_KEY   必填 (.env)
#   NCBI_API_KEY       可选但强烈推荐 (10 req/s vs 3 req/s)
#   N_WORKERS          默认 4,有 NCBI key 时可以 6-8
#
# 成本:
#   ~$5 跑一次完整三个 split (~3000 变体),挂 off-peak (UTC 16:30-00:30) 减半
#
# resume:
#   脚本会读取已存在的 agent_run_<split>_<N>.parquet,跳过已处理的变体。
#   想重头跑就先删那个文件。

set -u
cd "$(dirname "$0")/.."

# Source .env (python-dotenv also loads it, but export here so the bash
# script can show the keys are available and so subprocesses see them
# in their shell environment).
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    echo "ERROR: DEEPSEEK_API_KEY not set (neither in env nor .env)." >&2
    exit 1
fi
if [[ -z "${NCBI_API_KEY:-}" ]]; then
    echo "WARN: NCBI_API_KEY not set — NCBI limited to 3 req/s"
    echo "      Get one at https://www.ncbi.nlm.nih.gov/account/settings/"
fi

export N_WORKERS="${N_WORKERS:-4}"
LOG_DIR="data/cache/run_logs"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)

echo "════════════════════════════════════════════════════════════════"
echo " Overnight agent full-run"
echo "   Start time:   $(date)"
echo "   UTC time:     $(date -u +%H:%M)   (off-peak window 16:30-00:30 UTC)"
echo "   N_WORKERS:    $N_WORKERS"
echo "   NCBI_API_KEY: $([[ -n "${NCBI_API_KEY:-}" ]] && echo 'set' || echo 'UNSET')"
echo "════════════════════════════════════════════════════════════════"

# Run three splits sequentially. Each writes its own parquet and logs.
# Order chosen so the most important (temporal headline) runs first.
for SPLIT_N in "val_temporal_extended 1885" "val_holdgene_otof 205" "val_dvd_strong 1000"; do
    read SPLIT N <<< "$SPLIT_N"
    LOG="$LOG_DIR/${SPLIT}_${TS}.log"
    echo ""
    echo "── Running $SPLIT (N=$N) → $LOG ──"
    python3 -m src.scoring.run_agent_full "$SPLIT" "$N" 2>&1 | tee "$LOG"
    echo "── $SPLIT done at $(date) ──"
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " Full run complete: $(date)"
echo "════════════════════════════════════════════════════════════════"
