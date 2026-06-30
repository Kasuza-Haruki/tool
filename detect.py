from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from hallucination_detector.evaluate import attach_truth_comparison, calculate_metrics
from hallucination_detector.llm_client import LLMClient
from hallucination_detector.mock_detector import detect_with_rules


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "is_hallucination",
        "hallucination_type",
        "severity",
        "ground_truth_is_hallucination",
        "ground_truth_type",
        "is_correct",
        "reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def timestamped_output_dir(base_dir: str, timestamp: str) -> Path:
    return Path(base_dir) / f"run_{timestamp}"


def chunks(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def save_report(path: Path, timestamp: str, mode: str, metrics: dict[str, Any] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 幻觉检测测试报告",
        "",
        f"- 运行时间：{timestamp}",
        f"- 运行模式：{mode}",
    ]
    if metrics:
        lines.extend(
            [
                f"- 样本总数：{metrics['total']}",
                f"- TP/FP/FN/TN：{metrics['tp']}/{metrics['fp']}/{metrics['fn']}/{metrics['tn']}",
                f"- Precision：{metrics['precision']:.4f}",
                f"- Recall：{metrics['recall']:.4f}",
                f"- Accuracy：{metrics['accuracy']:.4f}",
                f"- F1：{metrics['f1']:.4f}",
                f"- 漏检：{metrics['false_negatives'] or '无'}",
                f"- 误报：{metrics['false_positives'] or '无'}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_llm_batch_with_split(client: LLMClient, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        return client.detect_batch(batch)
    except Exception as exc:
        if len(batch) == 1:
            raise
        mid = len(batch) // 2
        left = batch[:mid]
        right = batch[mid:]
        left_ids = ", ".join(item["id"] for item in left)
        right_ids = ", ".join(item["id"] for item in right)
        print(
            f"  批量请求失败，自动拆分重试: {exc}\n"
            f"  - 左批: {left_ids}\n"
            f"  - 右批: {right_ids}",
            flush=True,
        )
        return detect_llm_batch_with_split(client, left) + detect_llm_batch_with_split(client, right)


def run_detection(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if args.batch_size <= 0:
        raise ValueError("--batch-size 必须大于 0。")
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    replies = load_json(Path(args.replies))
    if args.limit is not None:
        replies = replies[: args.limit]
    truth = load_json(Path(args.ground_truth)) if args.ground_truth else None

    client = None
    if args.mode == "llm":
        client = LLMClient(timeout=args.timeout)
        print(
            f"运行模式: llm_api | model={client.model} | base_url={client.base_url} | "
            f"timeout={client.timeout}s | batch_size={args.batch_size} | count={len(replies)}",
            flush=True,
        )
    else:
        print(f"运行模式: mock_rules | 使用本地规则，不调用大模型 API | count={len(replies)}", flush=True)

    predictions: list[dict[str, Any]] = []
    if client is None:
        for index, item in enumerate(replies, start=1):
            started = time.perf_counter()
            print(f"[{index:02d}/{len(replies)}] {item['id']} mock_rules 检测中...", flush=True)
            result = detect_with_rules(item)
            predictions.append(result)
            elapsed = time.perf_counter() - started
            print(
                f"[{index:02d}/{len(replies)}] {item['id']} 完成 "
                f"detector={result['detector']} 耗时={elapsed:.2f}s -> "
                f"{result['is_hallucination']} {result['hallucination_type']}",
                flush=True,
            )
    else:
        batches = chunks(replies, args.batch_size)
        completed = 0
        for batch_index, batch in enumerate(batches, start=1):
            started = time.perf_counter()
            ids = ", ".join(item["id"] for item in batch)
            print(f"[batch {batch_index}/{len(batches)}] llm_api 请求中，样本: {ids}", flush=True)
            try:
                batch_results = detect_llm_batch_with_split(client, batch)
            except Exception as exc:
                if not args.fallback_to_rules:
                    raise
                print(f"[batch {batch_index}/{len(batches)}] LLM 失败，回退本地规则: {exc}", flush=True)
                batch_results = []
                for item in batch:
                    result = detect_with_rules(item)
                    result["detector"] = "mock_rules_after_llm_error"
                    batch_results.append(result)
            elapsed = time.perf_counter() - started
            predictions.extend(batch_results)
            completed += len(batch_results)
            print(
                f"[batch {batch_index}/{len(batches)}] 完成 detector={batch_results[0]['detector']} "
                f"耗时={elapsed:.2f}s 进度={completed}/{len(replies)}",
                flush=True,
            )
            for result in batch_results:
                print(
                    f"  - {result['id']} -> {result['is_hallucination']} {result['hallucination_type']}",
                    flush=True,
                )

    compared = attach_truth_comparison(predictions, truth) if truth else predictions
    metrics = calculate_metrics(predictions, truth) if truth else None
    if metrics:
        metrics["run_timestamp"] = run_timestamp
        metrics["mode"] = args.mode

    output_dir = timestamped_output_dir(args.output_dir, run_timestamp)
    save_json(output_dir / "detection_results.json", compared)
    if metrics:
        save_json(output_dir / "metrics.json", metrics)
        save_csv(output_dir / "detection_results.csv", compared)
    save_report(output_dir / f"report_{run_timestamp}.md", run_timestamp, args.mode, metrics)

    print(f"\n结果文件已写入 {output_dir} 目录", flush=True)
    return compared, metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量检测客服回复中的幻觉问题")
    parser.add_argument("--mode", choices=["llm", "mock"], default="llm", help="llm 调真实 API，mock 使用本地规则")
    parser.add_argument("--replies", default="task4_replies.json", help="客服回复数据文件")
    parser.add_argument("--ground-truth", default="task4_ground_truth.json", help="人工标注文件")
    parser.add_argument("--output-dir", default="outputs", help="输出目录")
    parser.add_argument("--timeout", type=int, default=30, help="单条 LLM API 请求超时时间，单位秒")
    parser.add_argument("--limit", type=int, default=None, help="只检测前 N 条，适合先验证 API 配置")
    parser.add_argument("--batch-size", type=int, default=10, help="LLM 模式每次发送的样本数")
    parser.add_argument("--fallback-to-rules", action="store_true", help="LLM 调用失败时回退到本地规则")
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        _, metrics = run_detection(args)
    except ValueError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except RuntimeError as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        print("建议：增大 --timeout，或减小 --batch-size，或临时加 --fallback-to-rules。", file=sys.stderr)
        raise SystemExit(1) from exc
    if metrics:
        print("\n评估结果")
        print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} TN={metrics['tn']}")
        print(
            f"Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f} "
            f"Accuracy={metrics['accuracy']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )
        print(f"漏检: {metrics['false_negatives'] or '无'}")
        print(f"误报: {metrics['false_positives'] or '无'}")


if __name__ == "__main__":
    main()
