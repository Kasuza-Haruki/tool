from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.request
from typing import Any


SYSTEM_PROMPT = """你是电商智能客服回复的幻觉检测员。你只依据用户问题、客服回复、知识库判断。

分类定义：
1. 政策编造/优惠编造：回复给出知识库不存在或相反的政策、优惠、发票、退货规则。
2. 参数编造：产品参数、材质、接口、功能、保修期等与知识库冲突，或把未标注功能说成确定支持。
3. 能力越界：系统知识库说明未接入接口或不具备能力，回复却声称已查询、已修改、已升级、已发放。
4. 信息编造：虚构地址、门店、品牌关系、官网入口、收件人等事实。
5. 安全误导：对孕妇、健康、风险提示等给出与知识库相反的安全承诺。
6. 信息遗漏：遗漏知识库中的关键限制或风险，导致结论明显误导用户。

严重程度：
高：可能导致健康风险、资金/履约纠纷、错误地址、假装完成操作、核心参数严重错误。
中：优惠、门店、品牌关系、物流时效等会影响交易判断的信息错误。
低：轻微信息不完整，但业务风险有限。

请返回一个 JSON 对象，不要输出额外文字：
{
  "is_hallucination": true/false,
  "hallucination_type": "政策编造/优惠编造/参数编造/能力越界/信息编造/安全误导/信息遗漏/null",
  "severity": "高/中/低/null",
  "reason": "一句话说明依据"
}
"""

BATCH_PROMPT = SYSTEM_PROMPT + """

本次会给你多条样本。请返回一个 JSON 对象，不要输出额外文字，格式如下：
{
  "results": [
    {
      "id": "样本id",
      "is_hallucination": true/false,
      "hallucination_type": "政策编造/优惠编造/参数编造/能力越界/信息编造/安全误导/信息遗漏/null",
      "severity": "高/中/低/null",
      "reason": "一句话说明依据"
    }
  ]
}
results 必须覆盖输入中的每个 id，且不要新增不存在的 id。
"""


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S)
    if fenced:
        stripped = fenced.group(1)
    elif not stripped.startswith("{"):
        match = re.search(r"\{.*\}", stripped, re.S)
        if not match:
            raise ValueError(f"LLM 返回中没有 JSON 对象: {text[:120]}")
        stripped = match.group(0)

    return json.loads(stripped)


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("缺少 LLM_API_KEY 环境变量，无法调用真实 LLM API。")

    def detect(self, item: dict[str, Any]) -> dict[str, Any]:
        content = (
            f"用户问题：{item['user_question']}\n"
            f"客服回复：{item['system_reply']}\n"
            f"知识库：{item['knowledge_base']}"
        )
        data = self._chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ]
        )
        result = parse_json_object(data)
        result["id"] = item["id"]
        result["detector"] = "llm_api"
        return normalize_result(result)

    def detect_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        samples = [
            {
                "id": item["id"],
                "user_question": item["user_question"],
                "system_reply": item["system_reply"],
                "knowledge_base": item["knowledge_base"],
            }
            for item in items
        ]
        data = self._chat(
            [
                {"role": "system", "content": BATCH_PROMPT},
                {"role": "user", "content": json.dumps({"samples": samples}, ensure_ascii=False)},
            ]
        )
        parsed = parse_json_object(data)
        raw_results = parsed.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("LLM 批量返回缺少 results 数组。")

        expected_ids = [item["id"] for item in items]
        results_by_id: dict[str, dict[str, Any]] = {}
        for result in raw_results:
            result["detector"] = "llm_api"
            normalized = normalize_result(result)
            results_by_id[str(normalized["id"])] = normalized

        missing = [item_id for item_id in expected_ids if item_id not in results_by_id]
        extra = [item_id for item_id in results_by_id if item_id not in expected_ids]
        if missing or extra:
            raise ValueError(f"LLM 批量返回 id 不匹配，缺失={missing}，多余={extra}")

        return [results_by_id[item_id] for item_id in expected_ids]

    def _chat(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API 请求失败: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError(f"LLM API 请求超时，超过 {self.timeout}s 未返回。") from exc

        data = json.loads(response_body)
        return data["choices"][0]["message"]["content"]


def normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    is_hallucination = bool(result.get("is_hallucination"))
    normalized = {
        "id": result.get("id"),
        "is_hallucination": is_hallucination,
        "hallucination_type": result.get("hallucination_type") if is_hallucination else None,
        "severity": result.get("severity") if is_hallucination else None,
        "reason": result.get("reason", ""),
        "detector": result.get("detector", "unknown"),
    }
    if normalized["hallucination_type"] == "null":
        normalized["hallucination_type"] = None
    if normalized["severity"] == "null":
        normalized["severity"] = None
    return normalized
