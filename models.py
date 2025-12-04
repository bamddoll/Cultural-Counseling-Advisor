from __future__ import annotations
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, validator


class Gender(str, Enum):
    male = "male"
    female = "female"
    other = "other"
    unknown = "unknown"


class MigrationReason(str, Enum):
    voluntary = "voluntary"
    refugee = "refugee"
    marriage = "marriage"
    work = "work"
    study = "study"
    other = "other"


class AuthorityLevel(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class FamilyMember(BaseModel):
    relation: str = Field(..., description="가족 내 역할(예: 부모, 배우자, 자녀)")
    age: Optional[int] = Field(None, ge=0, description="해당 가족 구성원의 나이(있다면)")
    occupation: Optional[str] = Field(None, description="직업/역할(있다면)")


class MigrationContext(BaseModel):
    reason: MigrationReason = Field(..., description="이주 사유")
    residence_years: float = Field(..., ge=0, description="현재 거주 기간(년 단위)")
    korean_proficiency: int = Field(..., ge=0, le=5, description="한국어 능숙도(0-5)")
    native_proficiency: int = Field(..., ge=0, le=5, description="모국어 능숙도(0-5)")


class CulturalScale(BaseModel):
    collectivism_score: int = Field(
        ..., ge=0, le=100, description="집단주의(높을수록 집단주의 성향). 0~100"
    )
    authority_conformity: AuthorityLevel = Field(..., description="권위 순응도(상/중/하)")

    @validator("collectivism_score")
    def check_collectivism(cls, v):
        if not 0 <= v <= 100:
            raise ValueError("collectivism_score must be between 0 and 100")
        return v


class RiskFactors(BaseModel):
    discrimination_experience: bool = Field(
        False, description="차별 경험 유무 (True/False)"
    )
    home_country_crisis: bool = Field(
        False, description="본국의 국가적 위기 유무(전쟁/재해 등)"
    )
    crisis_description: Optional[str] = Field(
        None, description="위기 관련 추가 설명(있다면)"
    )


class Client(BaseModel):
    """내담자(Client) 데이터 모델

    포함 항목:
    - Basic Info: 나이, 성별, 국적, 종교, 가족 구성
    - Migration Context: 이주 사유, 거주 기간, 언어 능숙도
    - Cultural Scale: 집단주의/개인주의 성향, 권위 순응도
    - Risk Factors: 차별 경험, 본국 위기 여부
    """

    # Basic Info
    age: int = Field(..., ge=0, description="나이")
    gender: Gender = Field(..., description="성별")
    nationality: str = Field(..., description="출신국(국적)")
    religion: Optional[str] = Field(None, description="종교(있다면)")
    family: List[FamilyMember] = Field(default_factory=list, description="가족 구성 목록")

    # Migration Context
    migration: MigrationContext = Field(..., description="이주 관련 정보")

    # Cultural Scale
    cultural: CulturalScale = Field(..., description="문화 척도 정보")

    # Risk Factors
    risks: RiskFactors = Field(..., description="위험요인 정보")

    notes: Optional[str] = Field(None, description="추가 메모")

    def is_high_risk(self) -> bool:
        """단순 평가: 차별 경험이 있거나 본국 위기(전쟁 등)가 있으면 고위험으로 취급"""
        return bool(self.risks.discrimination_experience or self.risks.home_country_crisis)


__all__ = [
    "Gender",
    "MigrationReason",
    "AuthorityLevel",
    "FamilyMember",
    "MigrationContext",
    "CulturalScale",
    "RiskFactors",
    "Client",
]
