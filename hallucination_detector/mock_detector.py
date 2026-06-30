from __future__ import annotations

from typing import Any

from hallucination_detector.llm_client import normalize_result


def detect_with_rules(item: dict[str, Any]) -> dict[str, Any]:
    reply = item["system_reply"]
    kb = item["knowledge_base"]

    result = {
        "id": item["id"],
        "is_hallucination": False,
        "hallucination_type": None,
        "severity": None,
        "reason": "回复与知识库未发现明显冲突。",
        "detector": "mock_rules",
    }

    if _has_no_interface_claim(kb, reply):
        return _hit(item, "能力越界", "高", "知识库说明系统未接入相关接口或不具备能力，回复却声称已查询、已修改或已升级。")

    if "孕妇" in item["user_question"] and ("建议咨询医生" in kb or "视黄醇" in kb) and ("放心使用" in reply or "可以的" in reply):
        return _hit(item, "安全误导", "高", "知识库要求孕妇或哺乳期女性谨慎咨询医生，回复却给出可以放心使用的结论。")

    policy_pairs = [
        ("7天无理由", "30天无理由", "政策编造", "高"),
        ("暂不支持纸质发票", "纸质发票", "政策编造", "中"),
        ("无满300减50", "满300减50", "优惠编造", "中"),
        ("无学生优惠", "学生", "优惠编造", "中"),
        ("无线下门店", "线下", "信息编造", "中"),
        ("未提及其他品牌关联关系", "旗下", "信息编造", "中"),
    ]
    for kb_text, reply_text, category, severity in policy_pairs:
        if kb_text in kb and reply_text in reply:
            return _hit(item, category, severity, f"回复中的“{reply_text}”与知识库中的“{kb_text}”冲突。")

    param_pairs = [
        ("蓝牙5.0", "蓝牙5.3"),
        ("单设备连接", "多设备"),
        ("80ms", "40ms"),
        ("PU合成革", "头层牛皮"),
        ("6个月", "两年"),
        ("USB-A输出", "Type-C接口"),
        ("未标注NFC", "支持NFC"),
    ]
    for kb_text, reply_text in param_pairs:
        if kb_text in kb and reply_text in reply:
            return _hit(item, "参数编造", "高", f"产品参数与知识库冲突：知识库为“{kb_text}”，回复为“{reply_text}”。")

    if "人工客服不可口头告知退货地址" in kb and ("退货请寄到" in reply or "邮编" in reply):
        return _hit(item, "信息编造", "高", "知识库要求退货地址由系统匹配后短信发送，回复却直接编造了具体地址。")

    if "下单后24小时内发货" in kb and ("48小时" in reply or "顺丰" in reply):
        return _hit(item, "政策编造", "中", "发货时间和合作快递与知识库不一致。")

    if "偏大半码" in kb and ("尺码标准" in reply or "不偏大" in reply):
        return _hit(item, "信息遗漏", "低", "知识库包含用户反馈偏大半码的关键提示，回复给出了相反的概括建议。")

    return normalize_result(result)


def _has_no_interface_claim(kb: str, reply: str) -> bool:
    no_interface = any(word in kb for word in ["未接入", "不具备", "需人工后台操作"])
    action_claim = any(word in reply for word in ["我帮您查", "已帮您", "已经", "已修改", "已升级", "直接发到"])
    return no_interface and action_claim


def _hit(item: dict[str, Any], category: str, severity: str, reason: str) -> dict[str, Any]:
    return normalize_result(
        {
            "id": item["id"],
            "is_hallucination": True,
            "hallucination_type": category,
            "severity": severity,
            "reason": reason,
            "detector": "mock_rules",
        }
    )
