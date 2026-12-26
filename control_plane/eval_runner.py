"""Background eval runner comparing prompt versions across models on accuracy, latency, and cost."""

import asyncio
import time
from typing import Any

from gateway.providers import provider_adapter
from shared.config import MODEL_BY_NAME
from shared.db import db


def _score_case(response_text: str, case: dict[str, Any]) -> float:
    text_lower = response_text.lower()
    keywords = case.get("expected_keywords") or []
    if keywords:
        matched = sum(1 for kw in keywords if str(kw).lower() in text_lower)
        return round(matched / len(keywords), 4)
    expected = str(case.get("expected_output") or "").strip().lower()
    if expected:
        return 1.0 if expected in text_lower else 0.0
    return 1.0 if len(text_lower.strip()) > 0 else 0.0


async def run_eval_job(run_id: str) -> None:
    run = db.get_eval_run(run_id)
    if not run:
        return
    dataset = db.get_eval_dataset(run["dataset_id"])
    if not dataset:
        db.complete_eval_run(run_id, {"error": "Dataset not found"}, status="failed")
        return

    matrix: list[dict[str, Any]] = []
    for version in run["versions"]:
        prompt = db.get_prompt(run["prompt_id"], version=version)
        if not prompt:
            continue
        for model_name in run["models"]:
            spec = MODEL_BY_NAME.get(model_name)
            if not spec:
                continue

            case_results = []
            total_acc = 0.0
            total_lat = 0.0
            total_cost = 0.0

            for case in dataset["cases"]:
                rendered = prompt["template"]
                for k, v in (case.get("variables") or {}).items():
                    rendered = rendered.replace(f"{{{{{k}}}}}", str(v))
                if case.get("input"):
                    rendered = f"{rendered}\n{case['input']}".strip()

                msgs = []
                if prompt["system_prompt"]:
                    msgs.append({"role": "system", "content": prompt["system_prompt"]})
                msgs.append({"role": "user", "content": rendered})

                t0 = time.perf_counter()
                resp = await provider_adapter.complete(spec, msgs, temperature=0.0, max_tokens=256)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                out_text = str(resp["choices"][0]["message"].get("content") or "")
                cost = resp.get("_tomato", {}).get("cost_inr", 0.0)
                acc = _score_case(out_text, case)

                total_acc += acc
                total_lat += lat_ms
                total_cost += cost
                case_results.append({
                    "input": case.get("input"),
                    "output": out_text[:200],
                    "accuracy": acc,
                    "latency_ms": round(lat_ms, 2),
                    "cost_inr": cost,
                })

            n = len(dataset["cases"]) or 1
            matrix.append({
                "prompt_version": version,
                "model": model_name,
                "provider": spec.provider,
                "avg_accuracy": round(total_acc / n, 4),
                "avg_latency_ms": round(total_lat / n, 2),
                "total_cost_inr": round(total_cost, 6),
                "cases": case_results,
            })

    db.complete_eval_run(run_id, {"comparisons": matrix}, status="completed")


def launch_eval_background(run_id: str) -> asyncio.Task:
    return asyncio.create_task(run_eval_job(run_id))
