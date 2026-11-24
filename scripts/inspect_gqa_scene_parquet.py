#!/usr/bin/env python3
"""Inspect the schema and first record of a GQA scene-graph Parquet mirror."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

parser = argparse.ArgumentParser()
parser.add_argument("path", type=Path)
args = parser.parse_args()
table = pq.read_table(args.path)
print(table.schema)
print(f"rows={table.num_rows}")
row = {name: table.column(name)[0].as_py() for name in table.column_names}
print(json.dumps(row, ensure_ascii=False, indent=2, default=str)[:12000])
