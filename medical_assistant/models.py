from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from .safety import SAFETY_VERSION


class PatientInfo(BaseModel):
    gender: str = Field(..., description="患者性别")
    age: int = Field(..., ge=0, le=120, description="患者年龄")
    medical_history: List[str] = Field(default_factory=list, description="既往病史")
    symptoms: List[str] = Field(default_factory=list, description="症状信息")
    location: str = Field(..., description="患者所在地")
    checkup_images: List[bytes] = Field(default_factory=list, description="检查报告图片原始字节")
    weight_kg: Optional[float] = Field(default=None, description="体重(kg)")
    height_cm: Optional[float] = Field(default=None, description="身高(cm)")
    # Sanitised, explicitly authorised wearable context.  It is deliberately
    # kept separate from symptoms/history so ranking code cannot mistake
    # activity totals for clinical findings.
    health_context: Dict[str, Any] = Field(default_factory=dict, description="已授权健康数据背景及质量元数据")
    personal_context: str = Field(default="", max_length=4500, description="经授权的个人历史背景，不作为本次症状或确诊依据")


class LiteratureReference(BaseModel):
    title: str
    source: str
    year: str
    link: str
    excerpt: str


class EvidenceSource(BaseModel):
    title: str
    source: str
    link: str
    excerpt: str
    category: str = "权威网页"


class EvidenceRecord(BaseModel):
    """Origin tracking; neither a source link nor a model claim proves validity."""
    id: str
    kind: str
    text: str
    source: str
    link: str = ""
    verification_scope: str = "未进行医学事实及结论支持性复核"


class TrialOpportunity(BaseModel):
    title: str
    nct_id: str = ""
    status: str = ""
    phase: str = ""
    condition: str = ""
    locations: List[str] = Field(default_factory=list)
    summary: str = ""
    why_relevant: str = ""
    link: str = ""


class PhenotypeProfile(BaseModel):
    extraction_status: Literal["not_run", "validated", "raw_only"] = "not_run"
    extraction_reason: str = ""
    primary_symptoms: List[str] = Field(default_factory=list)
    associated_symptoms: List[str] = Field(default_factory=list)
    negative_findings: List[str] = Field(default_factory=list)
    timeline: List[str] = Field(default_factory=list)
    severity: List[str] = Field(default_factory=list)
    body_regions: List[str] = Field(default_factory=list)
    aggravating_factors: List[str] = Field(default_factory=list)
    relieving_factors: List[str] = Field(default_factory=list)
    exposure_context: List[str] = Field(default_factory=list)
    structured_summary: str = ""
    information_gaps: List[str] = Field(default_factory=list)
    literature_query_terms: List[str] = Field(default_factory=list)
    trial_query_terms: List[str] = Field(default_factory=list)


class DiseasePrediction(BaseModel):
    disease_name: str
    probability: float
    confidence: str
    rationale: str
    matched_symptoms: List[str]
    matched_history: List[str]
    supporting_evidence: List[str]
    evidence_sources: List[EvidenceSource] = Field(default_factory=list)
    evidence_records: List[EvidenceRecord] = Field(default_factory=list)
    references: List[LiteratureReference] = Field(default_factory=list)
    department: str = ""
    diagnostic_tests: List[str] = Field(default_factory=list)
    source: str = "knowledge_base"


class DoctorRecommendation(BaseModel):
    expert_name: str
    title: str
    department: str
    hospital_name: str
    clinic_address: str
    appointment_method: str
    contact_info: str
    recommendation_reason: str
    official_website: str = ""
    public_account: str = ""
    phone: str = ""
    hospital_level: str = ""
    department_note: str = ""
    information_source: str = ""
    evidence_url: str = ""
    evidence_title: str = ""
    verified_at: str = ""
    verification_scope: str = ""


class LifeAdvice(BaseModel):
    daily_habits: List[str]
    disease_specific_advice: List[str]
    warning_signs: List[str]


class EngineeringMeta(BaseModel):
    workflow: List[str]
    prompt_template: str
    rag_hits: int
    request_id: str = ""
    memory_turn: int = 0
    llm_enabled: bool = False
    web_search_enabled: bool = False
    safety_version: str = SAFETY_VERSION
    data_sources: List[str] = Field(default_factory=list)
    candidate_status: str = ""


class PredictionOutput(BaseModel):
    patient_summary: str
    phenotype_profile: PhenotypeProfile = Field(default_factory=PhenotypeProfile)
    literature_references: List[LiteratureReference] = Field(default_factory=list)
    trial_opportunities: List[TrialOpportunity] = Field(default_factory=list)
    predicted_diseases: List[DiseasePrediction]
    doctor_recommendations: List[DoctorRecommendation]
    lifestyle_advice: LifeAdvice
    engineering_meta: EngineeringMeta
    disclaimer: str
    triage_level: str = "routine"
    safety_flags: List[str] = Field(default_factory=list)
    health_data_quality: Dict[str, Any] = Field(default_factory=dict)
    data_limitations: List[str] = Field(default_factory=list)
    diagnostic_scope: str = (
        "仅提供症状线索整理、风险分层和就医准备建议，不提供确诊、排除疾病或处方。"
    )
