"""Live medical knowledge supplied by Obsidian, with a short in-memory cache."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from copy import deepcopy
from threading import RLock
from typing import Any, Iterator

import yaml

from .tools.obsidian import ObsidianError, ObsidianVaultTool, get_obsidian_tool


logger = logging.getLogger(__name__)
SECTIONS = {
    "常见症状": "symptoms", "风险因素": "risk_factors", "检查项目": "diagnostic_tests",
    "证据与说明": "evidence_pool", "生活建议": "lifestyle_advice", "危险信号": "warning_signs",
}


def render_medical_note(name: str, profile: dict[str, Any]) -> str:
    """Return an in-memory payload for Obsidian, never an export file."""
    metadata = {
        "ccare_kind": "medical", "ccare_schema": 1, "name": name,
        "department": profile.get("department", "全科医学科"),
        "age_range": list(profile.get("age_range", [0, 120])),
        "gender_risk": list(profile.get("gender_risk", [])),
        "references": list(profile.get("references", [])),
    }
    lines = ["---", yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).strip(), "---", "", f"# {name}"]
    for heading, field in SECTIONS.items():
        lines.extend(["", f"## {heading}"])
        lines.extend(f"- {item}" for item in profile.get(field, []))
    lines.extend(["", "> 本条目为迁移的参考知识，来源及适用性仍需维护者核对；不构成诊断。", ""])
    return "\n".join(lines)


def parse_medical_note(content: str, path: str) -> tuple[str, dict[str, Any]]:
    """Accept explicit medical notes only; personal/model notes cannot become KB facts."""
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", content.replace("\r\n", "\n"), re.S)
    if not match:
        raise ValueError("知识条目缺少属性")
    try:
        metadata = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        raise ValueError("知识条目属性格式错误") from None
    if not isinstance(metadata, dict) or metadata.get("ccare_kind") != "medical":
        raise ValueError("不是医学知识条目")
    name = metadata.get("name")
    department = metadata.get("department")
    if not isinstance(name, str) or not name.strip() or not isinstance(department, str):
        raise ValueError("缺少疾病名称或科室")
    ages = metadata.get("age_range", [0, 120])
    if (not isinstance(ages, list) or len(ages) != 2
            or any(type(age) is not int for age in ages) or not 0 <= ages[0] <= ages[1] <= 120):
        raise ValueError("年龄范围无效")
    genders = metadata.get("gender_risk", [])
    if not isinstance(genders, list) or any(not isinstance(g, str) or g not in {"male", "female", "unknown"} for g in genders):
        raise ValueError("性别风险字段无效")
    profile: dict[str, Any] = {
        "department": department, "age_range": tuple(ages), "gender_risk": genders,
        "references": [], "knowledge_source": "Obsidian", "note_path": path,
    }
    current = ""
    for line in match.group(2).splitlines():
        if line.startswith("## "):
            current = SECTIONS.get(line[3:].strip(), "")
            if current:
                profile[current] = []
        elif current and re.match(r"^\s*[-*]\s+", line):
            profile[current].append(re.sub(r"^\s*[-*]\s+", "", line).strip())
    for field in SECTIONS.values():
        profile.setdefault(field, [])
    if not profile["symptoms"]:
        raise ValueError("知识条目缺少常见症状")
    refs = metadata.get("references", [])
    if not isinstance(refs, list):
        raise ValueError("参考资料格式无效")
    for reference in refs:
        if not isinstance(reference, dict):
            raise ValueError("参考资料格式无效")
        if not str(reference.get("link", "")).startswith(("https://", "http://")):
            continue
        profile["references"].append({
            key: str(reference.get(key, "")) for key in ("title", "source", "year", "link", "excerpt")
        })
    return name.strip(), profile


class ObsidianKnowledgeBase(Mapping):
    """Compatibility mapping for existing agents; Obsidian is the source of truth.

    Loading is lazy, after safety triage. Errors clear the cache rather than
    silently reverting to the old Python dictionary or serving stale knowledge.
    """

    def __init__(self, tool: ObsidianVaultTool | None = None):
        self._tool = tool
        self._lock = RLock()
        self._data: dict[str, dict[str, Any]] = {}
        self._loaded_at = float("-inf")
        self._source = None
        self.last_error = ""

    @property
    def tool(self) -> ObsidianVaultTool:
        return self._tool if self._tool is not None else get_obsidian_tool()

    def refresh(self, *, force: bool = False) -> dict[str, dict[str, Any]]:
        with self._lock:
            now = time.monotonic()
            tool = self.tool
            source = getattr(tool, "cache_identity", (tool.config.vault, tool.config.root, tool.config.executable))
            if not self.tool.enabled:
                self._data = {}
                self.last_error = ""
                self._source = None
                return {}
            if not force and source == self._source and now - self._loaded_at < self.tool.config.cache_seconds:
                return deepcopy(self._data)
            self.last_error = ""
            fresh = {}
            try:
                if self.tool.enabled:
                    if hasattr(tool, "medical_snapshot"):
                        notes = tool.medical_snapshot()
                    else:
                        notes = [{"path": p, "content": tool.read_note(p)} for p in tool.list_notes(tool.path("医学知识"))]
                    for note in notes:
                        path = note["path"]
                        try:
                            name, profile = parse_medical_note(note["content"], path)
                            if name in fresh:
                                raise ValueError("疾病名称重复")
                            fresh[name] = profile
                        except ValueError:
                            self.last_error = "部分 Obsidian 医学条目格式无效，已跳过"
            except ObsidianError as exc:
                fresh = {}
                self.last_error = str(exc)
                logger.warning("Obsidian medical knowledge unavailable")
            self._data = fresh
            self._loaded_at = now
            self._source = source
            return deepcopy(fresh)

    def __getitem__(self, key: str) -> dict[str, Any]:
        return self.refresh()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.refresh())

    def __len__(self) -> int:
        return len(self.refresh())

    def items(self):
        return self.refresh().items()

    def get(self, key: str, default: Any = None) -> Any:
        return self.refresh().get(key, default)
