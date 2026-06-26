import json
import csv
import sqlite3
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional
from ..ir.models import Workflow, SFTRecord


class BaseExporter(ABC):
    @abstractmethod
    def export(self, workflows: Iterator[Workflow], path: str, **kwargs) -> str:
        ...

    @abstractmethod
    def export_batch(self, workflows: List[Workflow], path: str, **kwargs) -> str:
        ...


class BaseSFTExporter(ABC):
    @abstractmethod
    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        ...

    @abstractmethod
    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        ...


class JSONLExporter(BaseExporter, BaseSFTExporter):
    def export(self, workflows: Iterator[Workflow], path: str, **kwargs) -> str:
        count = 0
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for wf in workflows:
                f.write(json.dumps(wf.to_dict(), default=str) + '\n')
                count += 1
        return path

    def export_batch(self, workflows: List[Workflow], path: str, **kwargs) -> str:
        return self.export(iter(workflows), path, **kwargs)

    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        count = 0
        with open(path, 'w', encoding='utf-8') as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), default=str) + '\n')
                count += 1
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class ParquetExporter(BaseExporter, BaseSFTExporter):
    def export(self, workflows: Iterator[Workflow], path: str, **kwargs) -> str:
        import pyarrow as pa
        import pyarrow.parquet as pq
        records = []
        for wf in workflows:
            rec = wf.to_dict()
            rec['_workflow_json'] = json.dumps(rec, default=str)
            records.append(rec)
        table = pa.Table.from_pylist(records)
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        pq.write_table(table, path)
        return path

    def export_batch(self, workflows: List[Workflow], path: str, **kwargs) -> str:
        return self.export(iter(workflows), path, **kwargs)

    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        import pyarrow as pa
        import pyarrow.parquet as pq
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        rows = [rec.to_dict() for rec in records]
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, path)
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class CSVExporter(BaseExporter):
    def export(self, workflows: Iterator[Workflow], path: str, **kwargs) -> str:
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'name', 'domain', 'difficulty', 'node_count', 'edge_count', 'complexity', 'workflow_json'])
            for wf in workflows:
                writer.writerow([wf.id, wf.metadata.name, wf.metadata.domain, wf.metadata.difficulty.name if wf.metadata.difficulty else '',
                                 len(wf.nodes), len(wf.edges), wf.metadata.complexity_score, json.dumps(wf.to_dict(), default=str)])
        return path

    def export_batch(self, workflows: List[Workflow], path: str, **kwargs) -> str:
        return self.export(iter(workflows), path, **kwargs)


class SQLiteExporter(BaseExporter, BaseSFTExporter):
    def export(self, workflows: Iterator[Workflow], path: str, **kwargs) -> str:
        conn = sqlite3.connect(path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS workflows
                     (id TEXT PRIMARY KEY, name TEXT, domain TEXT, difficulty TEXT,
                      node_count INTEGER, edge_count INTEGER, complexity REAL,
                      workflow_json TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS nodes
                     (id TEXT, workflow_id TEXT, name TEXT, node_type TEXT, description TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS edges
                     (id TEXT, workflow_id TEXT, source_id TEXT, target_id TEXT, edge_type TEXT)''')
        for wf in workflows:
            wf_json = json.dumps(wf.to_dict(), default=str)
            c.execute("INSERT OR REPLACE INTO workflows VALUES (?,?,?,?,?,?,?,?)",
                      (wf.id, wf.metadata.name, wf.metadata.domain,
                       wf.metadata.difficulty.name if wf.metadata.difficulty else '',
                       len(wf.nodes), len(wf.edges), wf.metadata.complexity_score, wf_json))
            for nid, node in wf.nodes.items():
                c.execute("INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?)",
                          (nid, wf.id, node.name, node.node_type.name if node.node_type else '', node.description))
            for edge in wf.edges:
                c.execute("INSERT OR REPLACE INTO edges VALUES (?,?,?,?,?)",
                          (edge.id, wf.id, edge.source_id, edge.target_id, edge.edge_type.name if edge.edge_type else ''))
        conn.commit(); conn.close()
        return path

    def export_batch(self, workflows: List[Workflow], path: str, **kwargs) -> str:
        return self.export(iter(workflows), path, **kwargs)

    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        conn = sqlite3.connect(path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS sft_records
                     (id TEXT PRIMARY KEY, task TEXT, difficulty TEXT, domain TEXT,
                      instruction TEXT, input TEXT, output TEXT,
                      backend TEXT, workflow_id TEXT, complexity REAL,
                      strategy TEXT, template TEXT, curriculum_level TEXT,
                      execution_validated INTEGER, quality_score REAL,
                      task_family TEXT, metadata_json TEXT)''')
        for rec in records:
            d = rec.to_dict()
            md = d.get("metadata", {})
            c.execute('''INSERT OR REPLACE INTO sft_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                      (d["id"], d["task"], d["difficulty"], d["domain"],
                       d["instruction"], d.get("input", ""), d["output"],
                       md.get("backend", ""), md.get("workflow_id", ""), md.get("complexity", 0.0),
                       md.get("strategy", ""), md.get("template", ""), md.get("curriculum_level", ""),
                       1 if md.get("execution_validated") else 0, md.get("quality_score", 1.0),
                       md.get("task_family", ""), json.dumps(md, default=str)))
        conn.commit(); conn.close()
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class DuckDBExporter(BaseSFTExporter):
    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        try:
            import duckdb
            conn = duckdb.connect(path)
            rows = [rec.to_dict() for rec in records]
            if rows:
                conn.execute("CREATE TABLE IF NOT EXISTS sft_records AS SELECT * FROM (SELECT NULL) WHERE 1=0")
                flat = []
                for r in rows:
                    md = r.get("metadata", {})
                    flat.append({
                        "id": r["id"], "task": r["task"], "difficulty": r["difficulty"],
                        "domain": r["domain"], "instruction": r["instruction"],
                        "input": r.get("input", ""), "output": r["output"],
                        "backend": md.get("backend", ""), "workflow_id": md.get("workflow_id", ""),
                        "complexity": md.get("complexity", 0.0), "curriculum_level": md.get("curriculum_level", ""),
                        "quality_score": md.get("quality_score", 1.0), "task_family": md.get("task_family", ""),
                    })
                conn.execute("DROP TABLE IF EXISTS sft_records")
                conn.execute("CREATE TABLE sft_records AS SELECT * FROM flat")
            conn.close()
        except ImportError:
            raise ValueError("duckdb not installed. Install with: pip install duckdb")
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class ArrowExporter(BaseSFTExporter):
    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        import pyarrow as pa
        import pyarrow.feather as feather
        rows = [rec.to_dict() for rec in records]
        flat = []
        for r in rows:
            md = r.get("metadata", {})
            flat.append({
                "id": r["id"], "task": r["task"], "difficulty": r["difficulty"],
                "domain": r["domain"], "instruction": r["instruction"],
                "input": r.get("input", ""), "output": r["output"],
                "backend": md.get("backend", ""), "workflow_id": md.get("workflow_id", ""),
                "complexity": md.get("complexity", 0.0), "curriculum_level": md.get("curriculum_level", ""),
                "quality_score": md.get("quality_score", 1.0), "task_family": md.get("task_family", ""),
                "metadata": json.dumps(md, default=str),
            })
        table = pa.Table.from_pylist(flat)
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        feather.write_feather(table, path)
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class HuggingFaceExporter(BaseSFTExporter):
    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        try:
            from datasets import Dataset, Features, Value, Sequence, ClassLabel
        except ImportError:
            raise ValueError("datasets not installed. Install with: pip install datasets")

        rows = []
        for rec in records:
            d = rec.to_dict()
            md = d.get("metadata", {})
            rows.append({
                "id": d["id"], "task": d["task"], "difficulty": d["difficulty"],
                "domain": d["domain"], "instruction": d["instruction"],
                "input": d.get("input", ""), "output": d["output"],
                "backend": md.get("backend", ""), "workflow_id": md.get("workflow_id", ""),
                "complexity": md.get("complexity", 0.0), "curriculum_level": md.get("curriculum_level", ""),
                "quality_score": md.get("quality_score", 1.0), "task_family": md.get("task_family", ""),
            })
        ds = Dataset.from_list(rows)
        ds.save_to_disk(path)
        return path

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


class SFTJSONLExporter(BaseSFTExporter):
    def export_records(self, records: Iterator[SFTRecord], path: str, **kwargs) -> str:
        return JSONLExporter().export_records(records, path, **kwargs)

    def export_records_batch(self, records: List[SFTRecord], path: str, **kwargs) -> str:
        return self.export_records(iter(records), path, **kwargs)


_EXPORTERS = {
    'jsonl': JSONLExporter(), 'parquet': ParquetExporter(),
    'csv': CSVExporter(), 'sqlite': SQLiteExporter(),
    'duckdb': DuckDBExporter(), 'arrow': ArrowExporter(),
    'hf': HuggingFaceExporter(), 'huggingface': HuggingFaceExporter(),
}

_SFT_EXPORTERS = {
    'jsonl': SFTJSONLExporter(), 'parquet': ParquetExporter(),
    'sqlite': SQLiteExporter(), 'duckdb': DuckDBExporter(),
    'arrow': ArrowExporter(), 'hf': HuggingFaceExporter(),
    'huggingface': HuggingFaceExporter(),
}


def get_exporter(fmt: str = 'jsonl') -> BaseExporter:
    exporter = _EXPORTERS.get(fmt.lower())
    if not exporter:
        raise ValueError(f"Unknown format: {fmt}. Available: {list(_EXPORTERS.keys())}")
    return exporter


def get_sft_exporter(fmt: str = 'jsonl') -> BaseSFTExporter:
    exporter = _SFT_EXPORTERS.get(fmt.lower())
    if not exporter:
        raise ValueError(f"Unknown SFT format: {fmt}. Available: {list(_SFT_EXPORTERS.keys())}")
    return exporter


def register_exporter(name: str, exporter: BaseExporter):
    _EXPORTERS[name] = exporter
