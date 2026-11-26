import json
import sys
from pathlib import Path

trace_path = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else "runs/company/v5_demo_v5_dev/starter/traces.jsonl"
)

with trace_path.open(encoding="utf-8") as f:
    row = json.loads(f.readline())

for d in row["days"]:
    print(
        "day %d | state=%s  | calls=%d  | wtok=%.1f  | profit=%.2f  | stock=%d  | stockout=%d"
        % (
            d["day"],
            d["status"],
            d["calls"],
            d["weighted_tokens"],
            d["day_profit"],
            d["ending_stock"],
            d["stockout_units"],
        )
    )
