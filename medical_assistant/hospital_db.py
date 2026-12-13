"""本地医院数据库 —— 预置 + 网络搜索结果自学习。

提供城市 + 科室级别的医院查询，优先返回本地已知数据；
网络搜索发现的新医院/科室会自动追加到 JSON 文件中长久保存。
"""

from __future__ import annotations

import copy
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from .models import DoctorRecommendation

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent / "data"
_SEED_PATH = _DATA_DIR / "hospital_db.json"
_DB_PATH = _DATA_DIR.parents[1] / "runtime" / "hospital_db.json"


# ══════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════

def _normalize_hospital_key(name: str) -> str:
    """标准化医院名作为 dict key：去掉空格与冗余后缀。"""
    key = str(name or "").strip()
    # 去掉"医院"后的冗余后缀
    key = re.sub(r"医院[^一-鿿]*$", "医院", key)
    return key


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ══════════════════════════════════════════════════════════
# 本地医院数据库
# ══════════════════════════════════════════════════════════

class HospitalDB:
    """本地医院数据库 —— JSON 文件持久化，线程安全。"""

    def __init__(self, db_path: Optional[Path] = None):
        self._path = db_path or _DB_PATH
        self._lock = Lock()
        self._data: Dict[str, Any] = {"version": 1, "hospitals": {}}
        self._loaded = False

    # ── 加载 / 保存 ──

    def load(self) -> Dict[str, Any]:
        with self._lock:
            if self._loaded:
                return self._data
            source = self._path
            if source == _DB_PATH and not source.exists():
                source = _SEED_PATH
            if source.exists():
                try:
                    raw = source.read_text(encoding="utf-8")
                    self._data = json.loads(raw)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning("Failed to load hospital DB: %s", exc)
                    self._data = {"version": 1, "hospitals": {}}
            else:
                self._data = {"version": 1, "hospitals": {}}
            self._loaded = True
            return self._data

    def save(self) -> None:
        with self._lock:
            self._data["updated_at"] = _now_iso()
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps(
                    self._data,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                self._path.write_text(payload, encoding="utf-8")
                logger.debug("Hospital DB saved (%d hospitals)", len(self._data.get("hospitals", {})))
            except OSError as exc:
                logger.warning("Failed to save hospital DB: %s", exc)

    # ── 查询 ──

    def get_hospital(self, name: str) -> Optional[Dict[str, Any]]:
        """按全名精确匹配医院。"""
        data = self.load()
        key = _normalize_hospital_key(name)
        return copy.deepcopy(data["hospitals"].get(key))

    def query_by_city(
        self,
        city: str,
        department: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """按城市（和可选科室）查询医院列表。

        返回的每个 hospital dict 中额外附带 `matched_department` 字段，
        方便调用方知道是哪一科匹配上了。
        """
        data = self.load()
        city_core = city.strip().removesuffix("市")
        if not city_core:
            return []
        results: List[Dict[str, Any]] = []

        for hospital in list(data.get("hospitals", {}).values()):
            h_city = str(hospital.get("city", "")).strip().removesuffix("市")
            if h_city != city_core:
                continue
            h_copy = copy.deepcopy(hospital)

            if department:
                depts = hospital.get("departments", {})
                # 仅精确匹配：科室名必须完全一致
                if department in depts:
                    h_copy["matched_department"] = copy.deepcopy(depts[department])
                    h_copy["match_type"] = "exact"
                    results.append(h_copy)
                # 非精确匹配不返回——交给 LLM 处理
            else:
                # 不限科室，返回所有科室
                h_copy["matched_departments"] = [
                    copy.deepcopy(dept) for dept in hospital.get("departments", {}).values()
                ]
                results.append(h_copy)

        return results

    def lookup(
        self,
        city: str,
        department: str,
        _hospital_hint: str = "",
    ) -> List[DoctorRecommendation]:
        """本地数据库查询 → 推荐列表（仅精确科室匹配）。

        只有数据库中已预置该科室时才会返回结果；
        科室名近似但不一致时留空，由上层走网页搜索 + LLM 补充。

        这是供 CareRecommendationAgent 调用的主入口。
        """
        hospitals = self.query_by_city(city, department=department)
        recommendations: List[DoctorRecommendation] = []

        for h in hospitals:
            dept = h.get("matched_department", {})
            dept_name = dept.get("name", department)
            # 推荐理由
            reason_parts = [f"{h['name']} {dept_name}，来自本地预置数据库。"]
            note = dept.get("note", "")
            if note:
                reason_parts.append(f"特色：{note}")

            phone = str(h.get("phone", "")).strip()
            # 构建预约方式
            appointment = str(h.get("appointment_method", ""))
            if not appointment:
                parts = []
                if h.get("website"):
                    parts.append(f"官网预约：{h['website']}")
                if h.get("public_account"):
                    parts.append(f"微信公众号：{h['public_account']}")
                appointment = "；".join(parts)

            recommendations.append(DoctorRecommendation(
                # 这是一条医院/科室推荐，不是已经核验到具体医生的专家推荐。
                expert_name="",
                title="",
                department=dept_name,
                hospital_name=h["name"],
                clinic_address=str(h.get("address", "")),
                appointment_method=appointment,
                contact_info=f"电话{phone}" if phone else "",
                recommendation_reason="".join(reason_parts),
                official_website=str(h.get("website", "") or dept.get("department_page", "")),
                public_account=str(h.get("public_account", "")),
                phone=phone,
                hospital_level=str(h.get("level", "")),
                department_note=str(dept.get("note", "")),
                information_source=str(dept.get("source") or h.get("source") or "本地医院数据库"),
                evidence_url=str(dept.get("evidence_url") or dept.get("department_page") or h.get("website", "")),
                evidence_title=str(dept.get("evidence_title", "")),
                verified_at=str(dept.get("verified_at") or dept.get("updated_at") or h.get("updated_at", "")),
                verification_scope=str(dept.get("verification_scope") or "hospital_department"),
            ))

        if recommendations:
            logger.info(
                "HospitalDB lookup: city=%s dept=%s matched=%d",
                city, department, len(recommendations),
            )
        return recommendations

    # ── 写入（自学习） ──

    def upsert_hospital(
        self,
        name: str,
        *,
        city: str = "",
        level: str = "",
        address: str = "",
        phone: str = "",
        website: str = "",
        public_account: str = "",
        appointment_method: str = "",
        source: str = "网络搜索",
    ) -> None:
        """新增或更新医院基本信息。"""
        data = self.load()
        key = _normalize_hospital_key(name)
        hospitals = data.setdefault("hospitals", {})

        existing = hospitals.get(key, {})
        merged = _merge_hospital(
            existing, name, city, level, address, phone,
            website, public_account, appointment_method, source,
        )
        hospitals[key] = merged
        self.save()

    def upsert_department(
        self,
        hospital_name: str,
        department_name: str,
        *,
        department_page: str = "",
        note: str = "",
        source: str = "网络搜索",
    ) -> None:
        """新增或更新科室信息。"""
        data = self.load()
        key = _normalize_hospital_key(hospital_name)
        hospitals = data.setdefault("hospitals", {})

        hospital = hospitals.get(key)
        if not hospital:
            # 仅知道科室但不知道医院基本信息时，先创建骨架
            hospital = {
                "name": hospital_name,
                "city": "",
                "level": "",
                "address": "",
                "phone": "",
                "website": "",
                "public_account": "",
                "appointment_method": "",
                "departments": {},
                "source": source,
                "updated_at": _now_iso(),
            }
            hospitals[key] = hospital

        departments = hospital.setdefault("departments", {})
        existing_dept = departments.get(department_name, {})
        merged_dept = {
            "name": department_name,
            "department_page": department_page or existing_dept.get("department_page", ""),
            "note": note or existing_dept.get("note", ""),
            "experts": existing_dept.get("experts", []),
            "source": source,
            "updated_at": _now_iso(),
        }
        departments[department_name] = merged_dept
        hospital["updated_at"] = _now_iso()
        self.save()

    def cache_search_result(
        self,
        hospital_name: str,
        city: str,
        department: str,
        *,
        website: str = "",
        phone: str = "",
        public_account: str = "",
        source_label: str = "网页搜索",
        evidence_url: str = "",
        evidence_title: str = "",
        verified_at: str = "",
    ) -> None:
        """快捷入口：把搜索结果写入本地数据库。

        会自动：
        - 创建/更新医院条目
        - 创建/更新科室条目
        - 只在确实有新信息时保存
        """
        changed = False

        data = self.load()
        key = _normalize_hospital_key(hospital_name)
        hospital = data.get("hospitals", {}).get(key, {})

        # 更新医院基本信息（非空字段覆盖）
        for field, new_val in [
            ("city", city),
            ("website", website),
            ("phone", phone),
            ("public_account", public_account),
        ]:
            if new_val and not hospital.get(field):
                hospital[field] = new_val
                changed = True

        # 确保科室存在
        departments = hospital.setdefault("departments", {})
        if department not in departments:
            departments[department] = {
                "name": department,
                "department_page": evidence_url or website,
                "note": "",
                "experts": [],
                "source": source_label,
                "evidence_url": evidence_url or website,
                "evidence_title": evidence_title,
                "verified_at": verified_at or _now_iso(),
                "verification_scope": "hospital_department",
                "updated_at": _now_iso(),
            }
            changed = True
        else:
            existing_dept = departments[department]
            for field, new_val in (
                ("department_page", evidence_url or website),
                ("evidence_url", evidence_url or website),
                ("evidence_title", evidence_title),
                ("verified_at", verified_at),
                ("source", source_label),
                ("verification_scope", "hospital_department"),
            ):
                if new_val and existing_dept.get(field) != new_val:
                    existing_dept[field] = new_val
                    changed = True

        if changed:
            hospital.setdefault("name", hospital_name)
            hospital["source"] = hospital.get("source", source_label)
            hospital["updated_at"] = _now_iso()
            data["hospitals"][key] = hospital
            self.save()
            logger.info(
                "HospitalDB cached: %s / %s from %s",
                hospital_name, department, source_label,
            )

    # ── 统计 ──

    @property
    def hospital_count(self) -> int:
        return len(self.load().get("hospitals", {}))


# ══════════════════════════════════════════════════════════
# 内部辅助
# ══════════════════════════════════════════════════════════

def _merge_hospital(
    existing: Dict[str, Any],
    name: str,
    city: str,
    level: str,
    address: str,
    phone: str,
    website: str,
    public_account: str,
    appointment: str,
    source: str,
) -> Dict[str, Any]:
    """将新数据合并到已有的 hospital dict 中，优先保留非空值。"""
    merged = dict(existing) if existing else {}

    merged.setdefault("name", name or existing.get("name", ""))
    if city:
        merged["city"] = city
    if level:
        merged["level"] = level
    if address:
        merged["address"] = address
    if phone:
        merged["phone"] = phone
    if website:
        merged["website"] = website
    if public_account:
        merged["public_account"] = public_account
    if appointment:
        merged["appointment_method"] = appointment

    merged.setdefault("departments", {})
    merged["source"] = source if source != existing.get("source") else existing.get("source", source)
    merged["updated_at"] = _now_iso()
    return merged


# ══════════════════════════════════════════════════════════
# 全局单例
# ══════════════════════════════════════════════════════════

_DB_INSTANCE: Optional[HospitalDB] = None


def get_hospital_db() -> HospitalDB:
    global _DB_INSTANCE
    if _DB_INSTANCE is None:
        _DB_INSTANCE = HospitalDB()
        _DB_INSTANCE.load()
    return _DB_INSTANCE
