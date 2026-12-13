"""JSON-safe account archive helpers, independent of the browser session."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from copy import deepcopy
from typing import Any

from backend.upload_validation import MAX_IMAGE_BYTES, MAX_IMAGE_FILES, detected_image_format


FORM_CHOICES = {
    "diag_gender": ["男", "女"],
    "diag_city_choice": ["石家庄", "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "其他/手动输入"],
    "diag_hist": ["无", "高血压", "糖尿病", "冠心病", "哮喘", "肝炎", "肾病", "胃病", "肿瘤", "手术史", "外伤史", "住院史", "其他…"],
    "diag_drug": ["无", "降压药", "降糖药", "抗凝药", "激素", "止痛药", "抗生素", "保健品", "中药", "其他…"],
    "diag_allergy": ["无", "青霉素", "头孢", "磺胺", "阿司匹林", "海鲜", "花粉", "酒精", "造影剂", "其他…"],
    "diag_family": ["无", "父亲高血压", "母亲糖尿病", "父母冠心病", "兄弟姐妹类似症状", "其他…"],
    "diag_expo": ["无", "家人感冒", "同事感冒", "近期外出旅行", "接触宠物", "粉尘/化学物", "近期接种疫苗", "其他…"],
    "diag_period": ["", "规律", "不规律", "已绝经", "哺乳期"],
    "diag_pregnant": ["", "不确定", "否", "是（已确认）", "备孕中"],
}
FORM_NUMBERS = {"diag_age": (1, 120, int), "diag_weight": (1, 300, float), "diag_height": (30, 250, float)}
FORM_TEXT = (
    "diag_city_custom", "diag_occupation", "diag_symptom_text", "diag_hist_custom",
    "diag_drug_custom", "diag_allergy_custom", "diag_family_custom", "diag_expo_custom",
    "diag_lmp", "diag_abnorm_m", "diag_checkup",
)
FORM_KEYS = tuple(FORM_CHOICES) + tuple(FORM_NUMBERS) + FORM_TEXT + ("diag_show_analysis_progress",)


def clean_diagnosis_form(value: object) -> dict[str, Any]:
    """Restore only known widget values of the right type and range."""
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key, choices in FORM_CHOICES.items():
        item = value.get(key)
        if isinstance(item, str) and item in choices:
            result[key] = item
    for key, (minimum, maximum, converter) in FORM_NUMBERS.items():
        item = value.get(key)
        if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
            if minimum <= item <= maximum:
                result[key] = converter(item)
    for key in FORM_TEXT:
        if isinstance(value.get(key), str):
            result[key] = value[key]
    if isinstance(value.get("diag_show_analysis_progress"), bool):
        result["diag_show_analysis_progress"] = value["diag_show_analysis_progress"]
    references = value.get("attachment_ids", [])
    if isinstance(references, list):
        result["attachment_ids"] = [item for item in references[:MAX_IMAGE_FILES] if isinstance(item, str)]
    return result


def archive_images(archive: dict, contents: list[bytes], names: list[str]) -> list[str]:
    """Deduplicate validated uploads by content, keeping files out of widget state."""
    if len(contents) > MAX_IMAGE_FILES or len(contents) != len(names):
        raise ValueError("检查图片数量无效")
    references = []
    for data, name in zip(contents, names):
        if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES or not detected_image_format(data):
            raise ValueError("检查图片内容无效")
        reference = hashlib.sha256(data).hexdigest()
        archive[reference] = {"name": str(name)[:240], "data_base64": base64.b64encode(data).decode("ascii")}
        references.append(reference)
    return references


def restore_images(archive: dict, references: list) -> tuple[list[bytes], list[str]]:
    contents, names = [], []
    for reference in references[:MAX_IMAGE_FILES]:
        item = archive.get(reference) if isinstance(reference, str) else None
        if not isinstance(item, dict) or not isinstance(item.get("data_base64"), str):
            raise ValueError("已保存的检查图片不完整，请重新上传")
        encoded = item["data_base64"]
        if len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
            raise ValueError("已保存的检查图片超过大小限制")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("已保存的检查图片无法读取，请重新上传") from exc
        if not data or len(data) > MAX_IMAGE_BYTES or not detected_image_format(data) or hashlib.sha256(data).hexdigest() != reference:
            raise ValueError("已保存的检查图片校验失败，请重新上传")
        contents.append(data)
        names.append(str(item.get("name") or "检查图片"))
    return contents, names


def referenced_attachments(state: dict, archive: dict) -> dict:
    """Keep files referenced by a draft, report or retained chat message."""
    references: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, dict):
            items = value.get("attachment_ids")
            if isinstance(items, list):
                references.update(item for item in items if isinstance(item, str))
            for key, item in value.items():
                if key != "attachments":
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(state)
    return {key: deepcopy(archive[key]) for key in references if key in archive}


def snapshot_digest(state: dict) -> str:
    encoded = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
