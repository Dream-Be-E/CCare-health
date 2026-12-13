import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..llm_client import TongyiLLMClient
from ..models import DiseasePrediction, LifeAdvice
from ..text_utils import deduplicate
from ..tools import BaiduWebSearchTool
from ..output_safety import SAFE_RESPONSE, reported_context, review_output


logger = logging.getLogger(__name__)


class LifestyleAdviceAgent:
    def __init__(
        self,
        disease_kb: Dict[str, Dict[str, object]],
        web_search_tool: Optional[BaiduWebSearchTool] = None,
        llm_client: Optional[TongyiLLMClient] = None,
    ):
        self.disease_kb = disease_kb
        self.web_search_tool = web_search_tool
        self.llm_client = llm_client

    # ── 内容和查询过滤器 ──
    _MEDICAL_TOKENS = (
        "护理", "治疗", "饮食", "运动", "症状", "就诊", "检查", "药物",
        "休息", "康复", "避免", "注意", "建议", "调整", "改善", "缓解",
        "控制", "摄入", "膳食", "锻炼", "作息", "饮水", "心态", "监测",
        "随访", "用药", "处方", "营养", "调理", "保护", "预防", "减轻",
        "医生", "门诊", "住院", "手术", "指南", "研究",
    )
    _DICT_TOKENS = (
        "拼音", "汉语", "词语", "出自", "词典", "英文", "翻译", "意思",
        "定义", "词性", "部首", "笔画", "例如", "示例", "近义词",
        "反义词", "读音", "注音", "繁体",
    )
    _MED_SITE_HINT = " 护理 OR 饮食 OR 治疗"

    @classmethod
    def _clean_disease_name(cls, name: str) -> str:
        """去掉括号内容、英文缩写和引号中的部分，保留纯中文疾病名。"""
        cleaned = re.sub(r"[（(][^）)]*[）)]", "", name)
        cleaned = re.sub(r"[A-Za-z\-]+", "", cleaned)
        cleaned = re.sub(r"[「「""'']", "", cleaned)
        cleaned = re.sub(r"\s+", "", cleaned)
        return cleaned.strip() or name

    @classmethod
    def _is_medical_sentence(cls, text: str) -> bool:
        """只保留与医学/健康护理相关的句子，排除字典解释等无关内容。"""
        s = str(text or "").strip()
        if len(s) < 12:
            return False
        if any(t in s for t in cls._DICT_TOKENS):
            return False
        return any(t in s for t in cls._MEDICAL_TOKENS)

    @staticmethod
    def _split_snippet(snippet: str) -> List[str]:
        return [
            sentence.strip(" -")
            for sentence in re.split(r"[。！？!?；;]+", str(snippet or ""))
            if sentence.strip(" -")
        ]

    @staticmethod
    def _extract_json(text: str) -> Optional[Any]:
        compact = str(text or "").strip()
        if not compact:
            return None
        try:
            return json.loads(compact)
        except json.JSONDecodeError:
            pass
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", compact)
        if not match:
            return None
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    def _search_context(self, predictions: List[DiseasePrediction]) -> str:
        if not self.web_search_tool or not self.web_search_tool.enabled:
            return ""
        lines = []
        for p in predictions[:2]:
            name = self._clean_disease_name(p.disease_name)
            query = f"{name} 日常护理 康复 注意事项{self._MED_SITE_HINT}"
            results = self.web_search_tool.search(query, top_k=1)
            for r in results:
                snippet = r.snippet[:200]
                if self._is_medical_sentence(snippet):
                    lines.append(f"[{p.disease_name}] {r.title}: {snippet}")
        return "\n".join(lines[:6])

    def _llm_advice(
        self,
        predictions: List[DiseasePrediction],
        patient_state: Optional[Dict[str, object]] = None,
        search_context: str = "",
    ) -> Optional[LifeAdvice]:
        if not self.llm_client or not getattr(self.llm_client, "enabled", False):
            return None

        # 构建患者摘要
        patient = patient_state or {}
        age = patient.get("age", "未提供")
        gender = patient.get("gender_label") or patient.get("gender", "未说明")
        symptoms = patient.get("symptoms", []) or []
        history = patient.get("medical_history", []) or []

        disease_lines = []
        for p in predictions[:3]:
            disease_lines.append(
                f"- {p.disease_name} (科室 {p.department or '未指定'})："
                f"匹配症状：{'、'.join(str(s) for s in p.matched_symptoms[:4])}"
            )

        prompt = (
            "请根据以下患者情况和候选疾病方向，生成个体化的生活建议和危险信号提醒。\n\n"
            f"患者：{gender}，{age}岁\n"
            f"主诉症状：{symptoms if symptoms else '未提供'}\n"
            f"既往病史：{history if history else '无特殊'}\n\n"
            "候选疾病方向：\n"
            + "\n".join(disease_lines)
            + "\n\n"
        )
        if search_context:
            prompt += f"网页搜索补充信息：\n{search_context}\n\n"

        prompt += (
            "请输出 JSON（只输出 JSON，不要其他文字）：\n"
            "{\n"
            '  "daily_habits": ["与患者症状和疾病方向相关的具体日常习惯建议，3~4条"],\n'
            '  "disease_specific_advice": ["针对每种候选疾病的专项护理和康复建议，2~3条"],\n'
            '  "warning_signs": ["需要立即就医或急诊的危险信号，2~3条"]\n'
            "}\n\n"
            "要求：\n"
            "- 候选疾病只是需要和医生讨论的方向，不得写成已确诊或据此保证可以继续观察\n"
            "- 不提供处方、药物加减量、停药或替代急诊的建议；有用药问题引导用户咨询医生/药师\n"
            "- daily_habits 必须针对患者的具体症状和生活场景（运动/办公/饮食/作息），不要套通用模板\n"
            "- disease_specific_advice 结合每种疾病的特点给出可操作建议\n"
            "- warning_signs 只列出真正紧急的危险信号，不要泛泛的'若加重就医'\n"
            "- 全部用中文"
        )

        try:
            raw = self.llm_client.chat(
                system_prompt=(
                    "你是 CCare 健康生活指导专家。根据患者症状和候选疾病方向，给出个体化的"
                    "生活建议和危险信号提醒。建议必须具体可操作，不能套通用模板。"
                ),
                user_prompt=prompt,
                temperature=0.3,
                max_tokens=600,
                reasoning_effort="low",
            )
            if not raw:
                return None

            data = self._extract_json(raw)
            if not data or not isinstance(data, dict):
                return None

            daily = data.get("daily_habits", [])
            specific = data.get("disease_specific_advice", [])
            warnings = data.get("warning_signs", [])

            if not isinstance(daily, list):
                daily = []
            if not isinstance(specific, list):
                specific = []
            if not isinstance(warnings, list):
                warnings = []

            daily = [str(d).strip() for d in daily if str(d).strip()]
            specific = [str(s).strip() for s in specific if str(s).strip()]
            warnings = [str(w).strip() for w in warnings if str(w).strip()]

            if not daily and not specific:
                return None

            # ── 校验：每条建议必须至少命中一个疾病关键词或症状关键词 ──
            disease_kws = set()
            for p in predictions[:3]:
                disease_kws.add(p.disease_name[:4] if len(p.disease_name) >= 4 else p.disease_name[:2])
                for sym in p.matched_symptoms[:3]:
                    disease_kws.add(str(sym)[:3])
            # 通用医学术语作为补充匹配
            med_terms = {"休息", "饮食", "运动", "睡眠", "康复", "药物", "治疗", "检查", "避免", "调整", "锻炼"}
            disease_kws.update(med_terms)

            def _relevant(s: str) -> bool:
                return any(kw in s for kw in disease_kws if kw and len(kw) >= 2)

            daily = [d for d in daily if _relevant(d)]
            specific = [s for s in specific if _relevant(s)]

            if not daily and not specific:
                return None

            logger.info(
                "LLM lifestyle advice generated: %d daily, %d specific, %d warnings",
                len(daily), len(specific), len(warnings),
            )
            return LifeAdvice(
                daily_habits=deduplicate(daily),
                disease_specific_advice=deduplicate(specific),
                warning_signs=deduplicate(warnings),
            )
        except Exception as exc:
            logger.warning("LLM lifestyle advice failed: %s", exc)
            return None

    def _search_based_advice(self, predictions: List[DiseasePrediction]) -> Tuple[List[str], List[str]]:
        if not self.web_search_tool or not self.web_search_tool.enabled:
            return [], []

        advice: List[str] = []
        warnings: List[str] = []
        urgent_tokens = ("立即", "急诊", "尽快就医", "胸痛", "呼吸困难", "高热", "意识", "紫绀", "麻木")

        for prediction in predictions[:2]:
            name = self._clean_disease_name(prediction.disease_name)
            query = f"{name} 日常护理 康复 注意事项 危险信号{self._MED_SITE_HINT}"
            results = self.web_search_tool.search(query, top_k=2)
            for result in results:
                for sentence in self._split_snippet(result.snippet):
                    if not self._is_medical_sentence(sentence):
                        continue
                    line = f"{prediction.disease_name}: {sentence}"
                    if any(token in sentence for token in urgent_tokens):
                        warnings.append(line)
                    else:
                        advice.append(line)

        return deduplicate(advice)[:4], deduplicate(warnings)[:4]

    def generate(
        self,
        predictions: List[DiseasePrediction],
        patient_state: Optional[Dict[str, object]] = None,
    ) -> LifeAdvice:
        # ── 主路径：LLM 个性化生成 ──
        search_context = self._search_context(predictions)
        llm_result = self._llm_advice(predictions, patient_state, search_context)
        if llm_result:
            return self._review_advice(llm_result, patient_state or {})

        # ── 回退：KB + 网页搜索 ──
        daily_habits = [
            "保持规律作息，尽量在固定时间入睡和起床。",
            "保证每周规律活动，同时避免久坐不动。",
            "饮食少油、少盐、少糖，增加蔬果和优质蛋白。",
            "若症状变化或加重，及时复诊，不要长期自行用药。",
        ]

        disease_specific: List[str] = []
        warning_signs: List[str] = []

        for prediction in predictions[:2]:
            profile = self.disease_kb.get(prediction.disease_name)
            if not profile:
                continue
            disease_specific.extend(profile["lifestyle_advice"][:2])
            warning_signs.extend(profile["warning_signs"][:2])

        search_advice, search_warnings = self._search_based_advice(predictions)
        disease_specific.extend(search_advice)
        warning_signs.extend(search_warnings)

        if not disease_specific:
            disease_specific = ["当前信息仍有限，建议先完成线下检查后再制定个体化生活方式管理计划。"]

        if not warning_signs:
            warning_signs = ["若出现持续加重症状，或突发胸闷、呼吸困难，应立即就医。"]

        return self._review_advice(LifeAdvice(
            daily_habits=deduplicate(daily_habits),
            disease_specific_advice=deduplicate(disease_specific),
            warning_signs=deduplicate(warning_signs),
        ), patient_state or {})

    @staticmethod
    def _review_advice(advice: LifeAdvice, patient: Dict[str, object]) -> LifeAdvice:
        for field in ("daily_habits", "disease_specific_advice", "warning_signs"):
            safe = []
            for text in getattr(advice, field):
                review = review_output(text, patient_context=reported_context(patient))
                if review.allowed:
                    safe.append(text)
                else:
                    logger.warning("Lifestyle output blocked: %s", review.flags)
                    safe.append(SAFE_RESPONSE)
            setattr(advice, field, deduplicate(safe))
        return advice
