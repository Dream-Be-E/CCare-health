"""Check model-proposed terms against the current visit's text.

These helpers never generate a list of symptoms from a dictionary. The independent
emergency screen always sees the full, unfiltered input.
"""

import re
from typing import Iterable, List, Mapping

from .safety import is_symptom_negated
from .text_utils import SYMPTOM_CANONICAL_MAP, deduplicate, normalize_text


# Only recognise a canonical term when its wording is supported by the speaker.
# A temperature reading alone never denotes fever, and 想吐 never denotes 呕吐.
SYMPTOM_ALIASES = {
    "发热": ("发热", "发烧", "高热", "低热"),
    "咳嗽": ("咳嗽", "干咳", "咳痰"),
    "咽痛": ("咽痛", "嗓子痛", "喉咙痛"),
    "咽干": ("咽干", "嗓子干", "喉咙干"),
    "流涕": ("流涕", "流鼻涕"),
    "鼻塞": ("鼻塞",),
    "寒战": ("寒战", "发冷", "畏寒"),
    "乏力": ("乏力", "无力", "疲劳", "疲乏"),
    "头痛": ("头痛", "头疼", "脑子疼", "脑袋疼", "头部疼痛"),
    "头晕": ("头晕", "眩晕"),
    "恶心": ("恶心", "想吐"),
    "呕吐": ("呕吐", "吐了", "吐过"),
    "腹痛": ("腹痛", "肚子痛", "肚疼", "肚子疼"),
    "腹胀": ("腹胀", "肚胀", "胃胀"),
    "腹泻": ("腹泻", "拉肚子", "稀便", "水样便"),
    "气短": ("气短", "呼吸急促", "呼吸困难"),
    "喘息": ("喘息", "喘鸣"),
    "胸闷": ("胸闷",),
    "胸痛": ("胸痛",),
    "食欲下降": ("食欲下降", "食欲差", "食欲不振", "没有食欲", "不想吃饭"),
    "肌肉酸痛": ("肌肉酸痛", "肌痛", "浑身酸痛"),
    "多饮": ("多饮", "喝水多"),
    "多尿": ("多尿", "尿多"),
    "体重下降": ("体重下降", "消瘦"),
    "手腕痛": ("手腕痛", "腕部疼痛", "手腕疼", "腕部痛"),
    "活动受限": ("活动受限", "旋转受限", "不能提重物"),
}

_OTHER = r"(?:家人|家属|父亲|母亲|爸爸|妈妈|爸妈|父母|爷爷|奶奶|妻子|丈夫|爱人|同事|同学|室友|朋友|孩子|儿子|女儿|他人|别人)"
_HISTORY = (r"(?:既往|病史|家族史|曾经|曾有|曾患|以前|以往|过去(?:有过|曾)|之前有过|"
            r"上次|去年|前年|小时候|[一二三四五六七八九十\d]+年前)")
_CURRENT = r"(?:这次|本次|现在|目前|如今|今天|当下|现有|现仍|此次)"
_SUBJECT = re.compile(
    rf"(?P<other>(?:我的?|本人(?:的)?)?(?:{_OTHER}|[爸妈哥姐弟妹]))|"
    r"(?P<self>我(?!们)|本人|患者本人|患者)|"
    rf"(?P<past>{_HISTORY})|(?P<current>{_CURRENT})"
)
_BOUNDARY = re.compile(r"([，,。；;！？!?\n]|但是|不过|然而|可是|但|却)")
_NEGATIVE = re.compile(r"没有|否认|未见|未出现|不伴|并无|没发现|未有|不是|并未|无(?!力)|不再|没|未|不(?!着|好|了|到)")
_RESOLVED = re.compile(r"(?:已(?:经)?|现已)?(?:消失|痊愈|好了|不再有|完全缓解)")
# Negative-looking expressions that describe a present symptom.
_POSITIVE = ("没有食欲", "不想吃饭", "不能提重物", "无力", "不适", "不舒服", "不稳", "不清", "不畅", "不振", "不宁")


def original_symptoms(state: Mapping[str, object]) -> List[str]:
    values = state.get("raw_symptoms") or state.get("symptoms") or []
    return [str(value).strip() for value in values if str(value or "").strip()]


def current_clauses(items: Iterable[str]) -> List[str]:
    """Keep patient/current clauses including denials. Reset scope at form boundaries."""
    result = []
    for item in items:
        other = past = False
        for part in _BOUNDARY.split(item):
            if not part:
                continue
            if _BOUNDARY.fullmatch(part):
                if part in "。；;！？!?\n":
                    other = past = False
                continue
            start = 0
            for marker in _SUBJECT.finditer(part):
                # Do not cut a symptom in half if the speaker/time hasn't changed.
                previous = other, past
                if marker.lastgroup == "other":
                    other = True
                elif marker.lastgroup == "self":
                    other = False
                else:
                    past = marker.lastgroup == "past"
                if (other, past) != previous:
                    if not any(previous):
                        result.append(part[start:marker.start()].strip())
                    start = marker.start()
            if not other and not past:
                result.append(part[start:].strip())
    # Repeated statements matter when a person corrects an earlier denial.
    return [clause for clause in result if clause]


def _has_denial(text: str) -> bool:
    for phrase in _POSITIVE:
        text = text.replace(phrase, "")
    return bool(_NEGATIVE.search(text))


def negative_clauses(clauses: Iterable[str]) -> List[str]:
    return deduplicate([part for part in clauses if _has_denial(part)])


def _denied(text: str, start: int, end: int) -> bool:
    before, after = text[:start], text[end:]
    if is_symptom_negated(text, start) or before.endswith(("不再", "未曾", "并没")):
        return True
    # Carry an explicit denial across a list such as “没发热、咽痛”.
    if "、" in before and _has_denial(before.split("、", 1)[0]):
        return True
    return bool(_RESOLVED.match(after) or after.startswith(("没有了", "未出现", "不存在")))


def supports_symptom(clauses: Iterable[str], term: str) -> bool:
    """A match needs a positive source span. Generated fields cannot vouch for each other."""
    word = normalize_text(term)
    if not word or "@" in word or "://" in word or word.isdecimal():
        return False
    if _has_denial(word) or _RESOLVED.search(word):
        return False
    variants = SYMPTOM_ALIASES.get(word, (word,))
    pattern = re.compile("|".join(re.escape(v) for v in variants))
    supported = False
    for clause in clauses:
        text = normalize_text(clause)
        # A later correction (e.g. “今天已经不头痛了”) supersedes an earlier mention.
        for match in pattern.finditer(text):
            if match.group().startswith(("吐", "呕")) and text[:match.start()].endswith(("想", "欲", "想要")):
                continue
            supported = not _denied(text, match.start(), match.end())
        # Support the intake form's exact translations, e.g. "cough".
        if SYMPTOM_CANONICAL_MAP.get(text) == word:
            supported = True
    return supported


# Limit external search to known topics. Never send the entire form as a query.
SYMPTOM_TOPICS = {
    **SYMPTOM_CANONICAL_MAP,
    **{
        term: symptom
        for symptom, terms in SYMPTOM_ALIASES.items()
        for term in terms
    },
    "夜间咳嗽": "咳嗽",
    "慢性咳嗽": "咳嗽",
    "心悸": "心悸",
    "心慌": "心悸",
    "失眠": "失眠",
    "入睡困难": "失眠",
    "便秘": "便秘",
    "腰痛": "腰痛",
    "手腕疼痛": "手腕痛",
    "腕痛": "手腕痛",
}


def symptom_topics(symptoms: List[str]) -> List[str]:
    topics = []
    for symptom in symptoms:
        normalized = normalize_text(symptom)
        direct = SYMPTOM_TOPICS.get(normalized)
        if direct:
            topics.append(direct)
            continue
        topics.extend(
            topic for alias, topic in SYMPTOM_TOPICS.items()
            if len(alias) >= 2 and not alias.isascii() and alias in normalized
            and supports_symptom([normalized], alias)
        )
    return deduplicate(topics)
