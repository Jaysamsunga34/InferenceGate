"""
Persistent Experiment and Telemetry Tracking Store for InferenceGate.
Logs all benchmark runs, routing decisions, model latencies, and constraint evaluations
into a structured SQLite database for persistent auditing and ML experimentation.
"""

import os
import sqlite3
import time
import json
from typing import Dict, Any, List, Optional

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DB_DIR = os.path.join(BASE_DIR, "experiments/tracking")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "inferencegate_tracking.db")


class ExperimentTracker:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    experiment_name TEXT,
                    model_id TEXT,
                    strategy TEXT,
                    prompt_hash TEXT,
                    task_category TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    ttft_ms REAL,
                    total_duration_ms REAL,
                    tokens_per_sec REAL,
                    estimated_cost_usd REAL,
                    objective_score REAL,
                    is_local INTEGER,
                    sla_violation INTEGER,
                    metadata_json TEXT
                )
            """)
            conn.commit()

    def log_run(self, run_data: Dict[str, Any]):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO experiment_runs (
                    run_id, timestamp, experiment_name, model_id, strategy,
                    prompt_hash, task_category, input_tokens, output_tokens,
                    ttft_ms, total_duration_ms, tokens_per_sec, estimated_cost_usd,
                    objective_score, is_local, sla_violation, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_data.get("run_id", f"run_{time.time_ns()}"),
                run_data.get("timestamp", time.time()),
                run_data.get("experiment_name", "general_inference"),
                run_data.get("model_id", ""),
                run_data.get("strategy", ""),
                run_data.get("prompt_hash", ""),
                run_data.get("task_category", ""),
                run_data.get("input_tokens", 0),
                run_data.get("output_tokens", 0),
                run_data.get("ttft_ms", 0.0),
                run_data.get("total_duration_ms", 0.0),
                run_data.get("tokens_per_sec", 0.0),
                run_data.get("estimated_cost_usd", 0.0),
                run_data.get("objective_score", 0.0),
                1 if run_data.get("is_local", True) else 0,
                1 if run_data.get("sla_violation", False) else 0,
                json.dumps(run_data.get("metadata", {}))
            ))
            conn.commit()

    def query_recent_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiment_runs ORDER BY timestamp DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            return [dict(r) for r in rows]


if __name__ == "__main__":
    tracker = ExperimentTracker()
    tracker.log_run({
        "run_id": f"test_run_{int(time.time())}",
        "experiment_name": "smoke_test",
        "model_id": "qwen-0.5b-4bit",
        "strategy": "adaptive",
        "task_category": "coding",
        "ttft_ms": 11.3,
        "total_duration_ms": 215.0,
        "tokens_per_sec": 298.0,
        "objective_score": 1.0,
    })
    runs = tracker.query_recent_runs(5)
    print(f"Persistent tracking operational. Found {len(runs)} recorded runs in {DB_PATH}")
