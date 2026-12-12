"""Streaming result exporters (JSON, JSONL, CSV, MOTChallenge)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .metrics import write_mot
from .schema import CSV_COLUMNS, SCHEMA_ID, SCHEMA_VERSION, FrameResult, object_to_csv_row


class ResultExporter:
    """Writes each frame as it is produced; the JSON document is finalised on ``close``."""

    def __init__(self, out_dir: Path, formats: list[str], metadata: dict[str, Any]) -> None:
        self.out_dir = out_dir
        self.formats = set(formats)
        self.metadata = metadata
        self.paths: dict[str, Path] = {}
        self._frames: list[dict[str, Any]] = []
        self._mot_rows: list[tuple] = []
        self._jsonl = self._csv_fh = self._csv = None
        if "jsonl" in self.formats:
            self.paths["jsonl"] = out_dir / "results.jsonl"
            self._jsonl = open(self.paths["jsonl"], "w", encoding="utf-8", newline="\n")
        if "csv" in self.formats:
            self.paths["csv"] = out_dir / "results.csv"
            self._csv_fh = open(self.paths["csv"], "w", encoding="utf-8", newline="")
            self._csv = csv.writer(self._csv_fh)
            self._csv.writerow(CSV_COLUMNS)
        if "json" in self.formats:
            self.paths["json"] = out_dir / "results.json"
        if "mot" in self.formats:
            self.paths["mot"] = out_dir / "results_mot.txt"

    def write(self, fr: FrameResult) -> None:
        d = fr.to_dict()
        if self._jsonl is not None:
            self._jsonl.write(json.dumps(d, ensure_ascii=False) + "\n")
        if self._csv is not None:
            for o in fr.objects:
                self._csv.writerow(object_to_csv_row(o))
        if "json" in self.formats:
            self._frames.append(d)
        if "mot" in self.formats:
            for o in fr.objects:
                if o.object_id is not None:
                    b = o.bounding_box
                    # MOT kareleri 1'den başlar.
                    self._mot_rows.append((fr.frame_id + 1, o.object_id, b.x1, b.y1, b.x2, b.y2, o.confidence))

    def close(self) -> dict[str, str]:
        if self._jsonl is not None:
            self._jsonl.close()
        if self._csv_fh is not None:
            self._csv_fh.close()
        if "json" in self.formats:
            doc = {"schema": SCHEMA_ID, "schema_version": SCHEMA_VERSION, "metadata": self.metadata, "frames": self._frames}
            self.paths["json"].write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        if "mot" in self.formats:
            write_mot(self.paths["mot"], self._mot_rows)
        return {k: str(v) for k, v in self.paths.items()}
