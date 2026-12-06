"""Export des résultats en JSON et CSV dans le dossier output/."""
import csv
import json
from datetime import datetime
from pathlib import Path

from core import config


def export(rows: list[dict], name: str) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = config.OUTPUT_DIR / f"{name}_{stamp}.json"
    csv_path = config.OUTPUT_DIR / f"{name}_{stamp}.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig : lisible dans Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
