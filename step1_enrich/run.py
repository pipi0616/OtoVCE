"""
step1_enrich/run.py — Step 1 入口(可双击 / cd 到项目根直接跑)

跑法(从项目根 hearing_agent/ 跑):
  python step1_enrich/run.py --check                # dry-run, 验证输入
  python step1_enrich/run.py --all                  # 全部跑完
  python step1_enrich/run.py --step domains         # 只跑某一步
  python step1_enrich/run.py --all --skip clean_predictors

或者用 module 形式:
  python -m step1_enrich.pipeline --all

内部 6 步顺序: enrich → domains → ps1_pm5 → temporal → hhl → clean_predictors
完整 I/O 表见 step1_enrich/README.md
"""
import sys
from pathlib import Path

# 把项目根加到 sys.path,这样 `from step1_enrich.pipeline import main` 能 work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step1_enrich.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
