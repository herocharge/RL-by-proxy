import csv
import gzip
import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
OUT = Path(__file__).resolve().parents[1] / "results" / "synthesis_comparison"


def save_records(name, rows, events):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    log = path.with_suffix(".jsonl.gz")
    tmp_log = log.with_suffix(".tmp")
    with gzip.open(tmp_log, "wt", encoding="utf-8") as handle:
        for event in events:
            handle.write(
                json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
            )
    tmp_log.replace(log)
    tmp.replace(path)
