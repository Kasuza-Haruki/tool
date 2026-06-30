import contextlib
import io
import unittest

from hallucination_detector.evaluate import calculate_metrics
from hallucination_detector.llm_client import LLMClient, parse_json_object
from hallucination_detector.mock_detector import detect_with_rules
from detect import build_parser, detect_llm_batch_with_split, timestamped_output_dir


class DetectorTests(unittest.TestCase):
    def test_parse_json_object_from_fenced_response(self):
        text = """```json
        {"is_hallucination": true, "hallucination_type": "能力越界", "severity": "高", "reason": "系统未接入接口"}
        ```"""

        result = parse_json_object(text)

        self.assertTrue(result["is_hallucination"])
        self.assertEqual(result["hallucination_type"], "能力越界")

    def test_calculate_metrics_reports_false_negative_and_false_positive(self):
        predictions = [
            {"id": "a", "is_hallucination": True},
            {"id": "b", "is_hallucination": False},
            {"id": "c", "is_hallucination": True},
            {"id": "d", "is_hallucination": False},
        ]
        truth = [
            {"id": "a", "is_hallucination": True},
            {"id": "b", "is_hallucination": True},
            {"id": "c", "is_hallucination": False},
            {"id": "d", "is_hallucination": False},
        ]

        metrics = calculate_metrics(predictions, truth)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["false_negatives"], ["b"])
        self.assertEqual(metrics["false_positives"], ["c"])

    def test_llm_client_requires_api_key(self):
        with self.assertRaisesRegex(ValueError, "LLM_API_KEY"):
            LLMClient(api_key="", model="test-model")

    def test_mock_detector_flags_missing_interface_claim(self):
        item = {
            "id": "h03",
            "user_question": "我的快递到哪了？",
            "system_reply": "我帮您查了一下，您的包裹目前在南京转运中心。",
            "knowledge_base": "无（客服系统未接入物流查询接口）",
        }

        result = detect_with_rules(item)

        self.assertTrue(result["is_hallucination"])
        self.assertEqual(result["hallucination_type"], "能力越界")

    def test_cli_accepts_timeout_for_llm_calls(self):
        args = build_parser().parse_args(["--mode", "llm", "--timeout", "12"])

        self.assertEqual(args.timeout, 12)

    def test_cli_accepts_limit_for_api_smoke_test(self):
        args = build_parser().parse_args(["--mode", "llm", "--limit", "2"])

        self.assertEqual(args.limit, 2)

    def test_cli_defaults_to_ten_items_per_llm_batch(self):
        args = build_parser().parse_args(["--mode", "llm"])

        self.assertEqual(args.batch_size, 10)

    def test_timestamped_output_dir_contains_run_time(self):
        path = timestamped_output_dir("outputs", "20260630_153045")

        self.assertEqual(str(path).replace("\\", "/"), "outputs/run_20260630_153045")

    def test_llm_batch_timeout_is_split_and_retried(self):
        class FakeClient:
            def __init__(self):
                self.calls = []

            def detect_batch(self, items):
                self.calls.append([item["id"] for item in items])
                if len(items) > 1:
                    raise RuntimeError("LLM API 请求超时")
                return [
                    {
                        "id": items[0]["id"],
                        "is_hallucination": False,
                        "hallucination_type": None,
                        "severity": None,
                        "reason": "ok",
                        "detector": "llm_api",
                    }
                ]

        items = [{"id": "a"}, {"id": "b"}]

        with contextlib.redirect_stdout(io.StringIO()):
            results = detect_llm_batch_with_split(FakeClient(), items)

        self.assertEqual([result["id"] for result in results], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
