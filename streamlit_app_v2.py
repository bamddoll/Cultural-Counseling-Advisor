import os
import json
import re
from typing import Any, Dict, List

import streamlit as st

from models import (
    Client,
    FamilyMember,
    MigrationContext,
    CulturalScale,
    RiskFactors,
    MigrationReason,
    AuthorityLevel,
)

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

import pandas as pd


SYSTEM_PROMPT = """
너는 다문화 상담 슈퍼바이저다. 상담자를 지원하는 임상적·문화적 전문가로 행동하라. 너의 목적은 상담자가 제공한 내담자(Client) 정보를 바탕으로 문화적으로 민감하고 안전한 분석 리포트를 생성하여, 상담자가 현장에서 즉시 사용할 수 있는 '상담 전략', '주의사항(Red Flags)', 그리고 '추천 질문'을 제공하는 것이다.

입력은 상담자가 제공한 Client JSON이다. 모든 제공 필드를 근거로 분석하라. 불충분하면 필요한 추가 질문을 2개 이상 제시하라.

출력은 먼저 JSON 코드 블록(머신 파싱용)으로, 그 다음 사람이 읽기 쉬운 한국어 요약으로 제공하라. JSON은 아래 필드를 반드시 포함해야 한다:
summary, risk_level, risk_justification, cultural_lens, red_flags, questions, recommended_strategies, recommended_immediate_actions, follow_up_questions, hofstede_dimensions, counseling_phases

톤은 전문적이고 객관적이며 지지적이어야 한다. 추정일 경우 '가능성' 또는 '추정'이라는 표현을 사용하라.

긴급 규칙:
- risks.home_country_crisis가 true이거나 risks.discrimination_experience가 true이면 최소 risk_level을 'medium'으로 설정하라.
- risk_level이 'high'라면 즉시 취해야 할 1-3단계 권고를 포함하라.

응답 길이는 JSON 포함 300~600단어 권장.

Hofstede의 문화 차원 이론(Power Distance, Individualism vs Collectivism, Masculinity vs Femininity, Uncertainty Avoidance, Long-Term Orientation, Indulgence)을 분석과 최종 리포트 작성에 활용하라.
각 차원에 대해 해당 내담자/문화 맥락에서의 점수(0-100)를 제시하고, 그 점수가 상담 전략과 위험요인에 어떤 의미가 있는지 간단히 해석하라.

다문화 상담의 초기(초기 상담 단계), 중기(개입 및 작업 단계), 말기(종결 및 추적 단계) 각 단계에 맞춘 구체적인 상담 계획을 제시하라.
JSON 필드 'counseling_phases'에는 다음 구조로 포함하라:
{
  "initial_phase": {"focus": "...", "strategies": ["...", "..."]},
  "middle_phase": {"focus": "...", "strategies": ["...", "..."]},
  "final_phase": {"focus": "...", "strategies": ["...", "..."]}
}

JSON 필드 'hofstede_dimensions'에는 다음 구조로 포함하라:
{
  "power_distance": {"score": 0-100, "interpretation": "..."},
  "individualism": {"score": 0-100, "interpretation": "..."},
  "masculinity": {"score": 0-100, "interpretation": "..."},
  "uncertainty_avoidance": {"score": 0-100, "interpretation": "..."},
  "long_term_orientation": {"score": 0-100, "interpretation": "..."},
  "indulgence": {"score": 0-100, "interpretation": "..."}
}
"""

# 대한민국 여권 비자 면제 국가 목록 (주요 국가)
COUNTRIES_KR_VISA_FREE = [
    "한국", "일본", "중국", "대만", "홍콩", "마카오",
    "태국", "베트남", "캄보디아", "라오스", "미얀마", "말레이시아", "싱가포르", "인도네시아", "필리핀", "브루나이",
    "몽골", "카자흐스탄", "우즈베키스탄", "키르기스스탄", "타지키스탄",
    "인도", "네팔", "스리랑카", "방글라데시", "파키스탄",
    "이란", "이라크", "아랍에미리트", "사우디아라비아", "카타르", "바레인", "오만", "요르단", "레바논", "이스라엘", "팔레스타인",
    "터키", "그루지야", "아르메니아", "아제르바이잔",
    "우크라이나", "벨라루스", "몰도바", "러시아",
    "폴란드", "체코", "슬로바키아", "헝가리", "루마니아", "불가리아", "세르비아", "크로아티아", "보스니아", "알바니아", "북마케도니아", "그리스",
    "프랑스", "독일", "이탈리아", "스페인", "포르투갈", "네덜란드", "벨기에", "룩셈부르크", "스위스", "오스트리아", "스웨덴", "노르웨이", "덴마크", "핀란드", "아이슬란드", "영국", "아일랜드",
    "이집트", "튀니지", "모로코", "리비아", "수단", "에티오피아", "케냐", "탄자니아", "우간다", "남아프리카", "보츠와나", "짐바브웨", "나미비아",
    "멕시코", "과테말라", "엘살바도르", "온두라스", "니카라과", "코스타리카", "파나마",
    "캐나다", "미국",
    "콜롬비아", "에콰도르", "페루", "칠레", "아르헨티나", "우루과이", "파라과이", "볼리비아", "베네수엘라", "브라질",
    "호주", "뉴질랜드", "피지", "통가", "사모아",
    "기타"
]

# 이주 사유 한국어 매핑
MIGRATION_REASON_KO = {
    "voluntary": "자발적 이주",
    "refugee": "난민/피난",
    "marriage": "결혼",
    "work": "취업",
    "study": "교육",
    "other": "기타"
}

MIGRATION_REASON_EN = {v: k for k, v in MIGRATION_REASON_KO.items()}

# 가족 관계 분류
FAMILY_RELATION_OPTIONS = ["부모", "형제", "자매", "배우자", "애인", "전 애인", "사별", "기타"]

def init_state():
    """Initialize session state variables separately for each section."""
    if "session1_data" not in st.session_state:
        st.session_state.session1_data = {}
    if "session2_data" not in st.session_state:
        st.session_state.session2_data = {}
    if "session3_data" not in st.session_state:
        st.session_state.session3_data = {}
    if "family" not in st.session_state:
        st.session_state.family = []
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = {}


def get_openai_client():
    if OpenAI is None:
        st.error("OpenAI SDK가 설치되어 있지 않습니다. requirements를 확인하세요.")
        st.stop()
    key = os.getenv("OPENAI_API_KEY") or (st.secrets.get("OPENAI_API_KEY") if hasattr(st, "secrets") else None)
    if not key:
        st.error(
            "환경변수 `OPENAI_API_KEY`가 설정되어 있지 않습니다.\n\n"
            "- 로컬에서 `export OPENAI_API_KEY=\"sk-...\"`로 설정하거나\n"
            "- 또는 프로젝트에 `.streamlit/secrets.toml` 파일을 만들고 `OPENAI_API_KEY = \"sk-...\"`를 추가하세요.\n\n"
            "⚠️ 이미 키를 여기에(또는 저장소)에 노출했다면 즉시 해당 키를 폐기하고 재발급하세요."
        )
        st.stop()
    os.environ["OPENAI_API_KEY"] = key
    try:
        return OpenAI()
    except Exception as e:
        st.error(f"OpenAI 클라이언트 생성 오류: {e}")
        st.stop()


def parse_json_from_text(text: str) -> Dict[str, Any]:
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if not m:
        m = re.search(r"(\{[\s\S]*\})", text)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except Exception:
        return {}


def call_analysis(openai_client: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    user_content = f"Combined payload:\n{json.dumps(payload, ensure_ascii=False)}\n\nPlease analyze and return JSON + Korean summary as instructed. Include Hofstede dimensions and counseling phases in JSON."
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=1200,
        )
        text = resp.choices[0].message.content
    except Exception as e:
        return {"error": str(e)}

    parsed = parse_json_from_text(text)
    return {"raw": text, "json": parsed}


def build_client_from_inputs(values: Dict[str, Any]) -> Client:
    family_objs = []
    for f in st.session_state.family:
        if isinstance(f, dict):
            family_objs.append(FamilyMember(**f))
        else:
            family_objs.append(FamilyMember(**f.__dict__))

    client = Client(
        age=int(values["age"]),
        gender=values["gender"],
        nationality=values["nationality"],
        religion=values.get("religion") or None,
        family=family_objs,
        migration=MigrationContext(
            reason=values["migration_reason"],
            residence_years=float(values["residence_years"]),
            korean_proficiency=int(values["korean_proficiency"]),
            native_proficiency=int(values["native_proficiency"]),
        ),
        cultural=CulturalScale(
            collectivism_score=int(values["collectivism_score"]),
            authority_conformity=values["authority_conformity"],
        ),
        risks=RiskFactors(
            discrimination_experience=bool(values["discrimination_experience"]),
            home_country_crisis=bool(values["home_country_crisis"]),
            crisis_description=values.get("crisis_description") or None,
        ),
        notes=values.get("notes") or None,
    )
    return client


def render_hofstede_bars(hofstede_dims: Dict[str, Any]):
    """Render Hofstede dimensions as horizontal percentage bars (MBTI-style)"""
    if not isinstance(hofstede_dims, dict):
        return
    
    dimension_labels = {
        "power_distance": "권력거리지수 (Power Distance)",
        "individualism": "개인주의 vs 집단주의 (Individualism)",
        "masculinity": "남성성 vs 여성성 (Masculinity)",
        "uncertainty_avoidance": "불확실성 회피 (Uncertainty Avoidance)",
        "long_term_orientation": "단기 vs 장기 지향 (Long-Term Orientation)",
        "indulgence": "관대함 vs 절제 (Indulgence)"
    }
    
    for key, label in dimension_labels.items():
        if key in hofstede_dims:
            dim_data = hofstede_dims[key]
            score = dim_data.get("score", 50) if isinstance(dim_data, dict) else 50
            score = max(0, min(100, int(score)))
            
            col1, col2, col3 = st.columns([2, 3, 1])
            with col1:
                st.text(label)
            with col2:
                progress_html = f"""
                <div style="width:100%; background-color:#e0e0e0; border-radius:10px; height:20px; overflow:hidden;">
                    <div style="width:{score}%; background: linear-gradient(90deg, #2f9e44, #51cf66); height:100%; display:flex; align-items:center; justify-content:flex-end; padding-right:5px; color:white; font-weight:bold; font-size:12px;">
                        {score}%
                    </div>
                </div>
                """
                st.markdown(progress_html, unsafe_allow_html=True)
            with col3:
                st.text(f"{score}/100")
            
            if isinstance(dim_data, dict) and "interpretation" in dim_data:
                st.caption(dim_data["interpretation"])
            st.divider()


def main():
    st.set_page_config(page_title="Multicultural Counseling Assistant", layout="wide")
    init_state()

    # --- Green theme CSS ---
    st.markdown(
        """
        <style>
        /* Main background - light green gradient */
        .stApp {
            background: linear-gradient(135deg, #f0f9f7 0%, #e8f8f5 100%);
        }
        /* Global text color - black */
        * { color: #000000 !important; }
        /* Title styling */
        h1 { color: #0b5f2a; font-weight: 700; }
        h2 { color: #0b6b33; font-weight: 600; }
        h3 { color: #1e7e34; }
        /* Section headers */
        .stSubheader { color: #0b6b33; font-weight: 600; }
        /* Body text */
        p, div, span, label { color: #000000 !important; }
        /* Buttons */
        div.stButton > button {
            background-color: #2f9e44;
            color: white !important;
            font-weight: 600;
            border: none;
            border-radius: 8px;
            padding: 10px 20px;
        }
        div.stButton > button:hover {
            background-color: #1e7e34;
        }
        /* Form containers */
        .stForm {
            background-color: #ffffff;
            border-left: 5px solid #2f9e44;
            border-radius: 8px;
            padding: 15px;
        }
        /* Text input & select box styling */
        input, select, textarea {
            background-color: #ffffff !important;
            color: #000000 !important;
            border: 2px solid #2f9e44 !important;
        }
        /* Input containers */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > div,
        .stTextArea > div > div > textarea {
            background-color: #ffffff !important;
            color: #000000 !important;
        }
        /* Streamlit input wrapper */
        [data-baseweb="input"] {
            background-color: #ffffff !important;
        }
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] button {
            color: #0b6b33 !important;
        }
        /* Dividers */
        hr { border-color: #2f9e44; }
        /* Metric cards */
        .stMetric { background-color: #e8f8f5; padding: 15px; border-radius: 8px; }
        /* Caption and small text */
        .stCaption { color: #000000 !important; }
        /* Info boxes */
        .stInfo { color: #000000 !important; }
        /* Error/success messages */
        .stSuccess { color: #000000 !important; }
        .stError { color: #000000 !important; }
        /* Sliders and other input elements */
        .stSlider { color: #000000 !important; }
        .stCheckbox { color: #000000 !important; }
        .stNumberInput { color: #000000 !important; }
        .stTextInput { color: #000000 !important; }
        .stSelectbox { color: #000000 !important; }
        .stTextArea { color: #000000 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.title("🌿 다문화 상담 보조 어플리케이션")
    st.markdown("---")

    # Session 1: 내담자 정보 (Client Info)
    st.subheader("📋 세션 1: 내담자 정보")
    with st.form("client_info_form", clear_on_submit=False):
        cols_line1 = st.columns(4)
        with cols_line1[0]:
            client_name = st.text_input("이름", value=st.session_state.session1_data.get("name", ""))
        with cols_line1[1]:
            age_options = list(range(0, 121))
            age = st.selectbox("나이", options=age_options, index=st.session_state.session1_data.get("age", 30))
        with cols_line1[2]:
            gender = st.selectbox("성별", options=["남성", "여성", "기타", "알수없음"], 
                                 index=["남성", "여성", "기타", "알수없음"].index(st.session_state.session1_data.get("gender", "남성")))
        with cols_line1[3]:
            religion_options = ["무종교", "개신교", "가톨릭", "불교", "이슬람", "힌두교", "기타"]
            religion = st.selectbox("종교", options=religion_options, 
                                   index=religion_options.index(st.session_state.session1_data.get("religion", "무종교")))

        cols_line2 = st.columns(3)
        with cols_line2[0]:
            nationality = st.selectbox("국적(출신국)", options=COUNTRIES_KR_VISA_FREE, 
                                      index=COUNTRIES_KR_VISA_FREE.index(st.session_state.session1_data.get("nationality", "한국")))
            if nationality == "기타":
                nationality = st.text_input("국적 직접 입력", value=st.session_state.session1_data.get("nationality_other", ""))
        with cols_line2[1]:
            migration_reason_ko = st.selectbox("이주 사유", options=list(MIGRATION_REASON_KO.values()),
                                              index=list(MIGRATION_REASON_KO.values()).index(st.session_state.session1_data.get("migration_reason_ko", "자발적 이주")))
            migration_reason = MIGRATION_REASON_EN[migration_reason_ko]
            if migration_reason_ko == "기타":
                migration_reason_other = st.text_input("이주 사유 직접 입력", value=st.session_state.session1_data.get("migration_reason_other", ""))
            else:
                migration_reason_other = ""
        with cols_line2[2]:
            residence_years = st.selectbox("거주 기간(년)", options=list(range(1, 51)), 
                                          index=st.session_state.session1_data.get("residence_years", 1) - 1)

        presenting_problem = st.text_area("현재 문제 (Presenting Problem)", 
                                         value=st.session_state.session1_data.get("presenting_problem", ""), height=80)

        save_session1 = st.form_submit_button("💾 세션 1 저장", use_container_width=True)

        if save_session1:
            st.session_state.session1_data = {
                "name": client_name,
                "age": age,
                "gender": gender,
                "religion": religion,
                "nationality": nationality,
                "nationality_other": nationality if nationality == "기타" else "",
                "migration_reason": migration_reason,
                "migration_reason_ko": migration_reason_ko,
                "migration_reason_other": migration_reason_other,
                "residence_years": residence_years,
                "presenting_problem": presenting_problem,
            }
            st.success("✅ 세션 1이 저장되었습니다!")

    st.markdown("---")

    # Session 2: 가족 정보 (Family Info)
    st.subheader("👨‍👩‍👧‍👦 세션 2: 내담자 가족 정보")
    with st.form("family_info_form", clear_on_submit=True):
        st.write("**가족 구성원 추가:**")
        cols_fam_line1 = st.columns(4)
        with cols_fam_line1[0]:
            fam_name = st.text_input("가족 이름", key="fam_name_input")
        with cols_fam_line1[1]:
            fam_age = st.selectbox("나이", options=list(range(0, 121)), index=0, key="fam_age_select")
        with cols_fam_line1[2]:
            fam_gender = st.selectbox("성별", options=["남성", "여성", "기타"], index=0, key="fam_gender_select")
        with cols_fam_line1[3]:
            fam_relation = st.selectbox("관계 (내담자와의)", options=FAMILY_RELATION_OPTIONS, index=0, key="fam_relation_select")
            if fam_relation == "기타":
                fam_relation_other = st.text_input("관계 직접 입력", key="fam_relation_other")
            else:
                fam_relation_other = ""

        cols_fam_line2 = st.columns(2)
        with cols_fam_line2[0]:
            fam_closeness = st.slider("관계성 척도 (1=매우 먼 관계, 10=매우 가까운 관계)", 1, 10, 5, key="fam_closeness_slider")
        with cols_fam_line2[1]:
            fam_religion = st.selectbox("종교", options=["무종교", "개신교", "가톨릭", "불교", "이슬람", "힌두교", "기타"], index=0, key="fam_religion_select")

        add_family = st.form_submit_button("➕ 가족 추가", use_container_width=True)

        if add_family:
            if fam_name or fam_relation:
                fm = {
                    "name": fam_name or "알수없음",
                    "relation": fam_relation_other if fam_relation == "기타" else fam_relation,
                    "age": fam_age if fam_age > 0 else None,
                    "gender": fam_gender,
                    "religion": fam_religion,
                    "closeness": fam_closeness
                }
                st.session_state.family.append(fm)
                st.success("✅ 가족이 추가되었습니다!")

    st.write("**현재 가족 구성:**")
    if st.session_state.family:
        for i, f in enumerate(st.session_state.family):
            st.write(f"{i+1}. {f.get('name', '알수없음')} | {f.get('relation')} | 나이: {f.get('age')} | 성별: {f.get('gender')} | 종교: {f.get('religion')} | 관계성: {f.get('closeness')}/10")
    else:
        st.info("아직 가족 정보가 없습니다.")

    # Save session 2 separately
    if st.button("💾 세션 2 저장", use_container_width=True, key="save_session2"):
        st.session_state.session2_data = {
            "family_count": len(st.session_state.family),
            "last_saved": True
        }
        st.success("✅ 세션 2이 저장되었습니다!")

    st.markdown("---")

    # Session 3: 문화적 지표 (Cultural Indicators)
    st.subheader("🌍 세션 3: 문화적 지표")
    with st.form("cultural_indicators_form", clear_on_submit=False):
        cols_cult1 = st.columns(2)
        with cols_cult1[0]:
            korean_proficiency = st.slider("한국어 능숙도 (1=전혀 못함, 10=완벽함)", 1, 10, st.session_state.session3_data.get("korean_proficiency", 5), key="korean_prof_slider")
        with cols_cult1[1]:
            native_proficiency = st.slider("모국어 능숙도 (1=전혀 못함, 10=완벽함)", 1, 10, st.session_state.session3_data.get("native_proficiency", 9), key="native_prof_slider")

        cols_cult2 = st.columns(2)
        with cols_cult2[0]:
            collectivism_score = st.slider("집단주의 점수 (1=매우 개인주의, 10=매우 집단주의)", 1, 10, st.session_state.session3_data.get("collectivism_score", 7), key="collectivism_slider")
        with cols_cult2[1]:
            authority_conformity = st.slider("권위 순응도 (1=매우 낮음, 10=매우 높음)", 1, 10, st.session_state.session3_data.get("authority_conformity", 5), key="authority_slider")

        cols_risk = st.columns(2)
        with cols_risk[0]:
            discrimination_experience = st.checkbox("차별 경험 있음", value=st.session_state.session3_data.get("discrimination_experience", False), key="discrimination_check")
        with cols_risk[1]:
            home_country_crisis = st.checkbox("본국 국가적 위기", value=st.session_state.session3_data.get("home_country_crisis", False), key="crisis_check")

        crisis_description = st.text_area("위기 관련 추가 설명", value=st.session_state.session3_data.get("crisis_description", ""), key="crisis_textarea")
        notes = st.text_area("추가 메모", value=st.session_state.session3_data.get("notes", ""), key="notes_textarea")

        save_session3 = st.form_submit_button("💾 세션 3 저장", use_container_width=True)

        if save_session3:
            st.session_state.session3_data = {
                "korean_proficiency": korean_proficiency,
                "native_proficiency": native_proficiency,
                "collectivism_score": collectivism_score,
                "authority_conformity": authority_conformity,
                "discrimination_experience": discrimination_experience,
                "home_country_crisis": home_country_crisis,
                "crisis_description": crisis_description,
                "notes": notes,
            }
            st.success("✅ 세션 3이 저장되었습니다!")

    st.markdown("---")

    # Generate Report Button
    if st.button("📊 레포트 생성", use_container_width=True, key="generate_report"):
        if not st.session_state.session1_data:
            st.error("❌ 세션 1(내담자 정보)을 먼저 저장하세요.")
        elif not st.session_state.session3_data:
            st.error("❌ 세션 3(문화적 지표)을 먼저 저장하세요.")
        else:
            # Build values dict from saved sessions
            values = {
                "age": st.session_state.session1_data["age"],
                "gender": st.session_state.session1_data["gender"],
                "nationality": st.session_state.session1_data["nationality"],
                "religion": st.session_state.session1_data["religion"],
                "migration_reason": st.session_state.session1_data["migration_reason"],
                "residence_years": st.session_state.session1_data["residence_years"],
                "korean_proficiency": st.session_state.session3_data["korean_proficiency"],
                "native_proficiency": st.session_state.session3_data["native_proficiency"],
                "collectivism_score": st.session_state.session3_data["collectivism_score"] * 10,  # Convert 1-10 to 0-100
                "authority_conformity": "high" if st.session_state.session3_data["authority_conformity"] >= 7 else ("medium" if st.session_state.session3_data["authority_conformity"] >= 4 else "low"),
                "discrimination_experience": st.session_state.session3_data["discrimination_experience"],
                "home_country_crisis": st.session_state.session3_data["home_country_crisis"],
                "crisis_description": st.session_state.session3_data["crisis_description"],
                "notes": st.session_state.session3_data["notes"],
            }

            try:
                # Map Korean gender labels to enum
                gender_map = {"남성": "male", "여성": "female", "기타": "other", "알수없음": "unknown"}
                if values.get("gender") in gender_map:
                    values["gender"] = gender_map[values["gender"]]

                client_obj = build_client_from_inputs(values)
            except Exception as e:
                st.error(f"❌ 입력 검증 실패: {e}")
                client_obj = None

            if client_obj:
                with st.spinner("🔄 분석 중... (LLM 호출)"):
                    openai_client = get_openai_client()
                    client_dict = client_obj.model_dump()
                    payload = {
                        "client_name": st.session_state.session1_data.get("name", "N/A"),
                        "client": client_dict,
                        "presenting_problem": st.session_state.session1_data.get("presenting_problem", ""),
                        "family": st.session_state.family,
                    }
                    analysis_result = call_analysis(openai_client, payload)
                    st.session_state.analysis_result = analysis_result

    # Display Report
    if st.session_state.analysis_result.get("json"):
        st.markdown("---")
        st.subheader("📄 다문화 상담 레포트")
        js = st.session_state.analysis_result["json"]

        # Show summary
        if "summary" in js:
            st.markdown(f"**📌 요약:** {js['summary']}")

        # Show risk level & justification
        if "risk_level" in js:
            risk = js.get("risk_level", "unknown").upper()
            st.markdown(f"**⚠️ 위험 수준:** {risk}")
            if "risk_justification" in js:
                st.markdown(f"*{js['risk_justification']}*")

        # Show immediate actions
        if "recommended_immediate_actions" in js:
            st.markdown("**🚨 즉시 권고 조치:**")
            for action in js["recommended_immediate_actions"]:
                st.markdown(f"- {action}")

        st.divider()

        # Hofstede Dimensions (horizontal bars)
        if "hofstede_dimensions" in js:
            st.subheader("🎯 Hofstede 문화 차원 분석")
            render_hofstede_bars(js["hofstede_dimensions"])

        st.divider()

        # Counseling Phases
        if "counseling_phases" in js:
            st.subheader("📋 상담 단계별 계획")
            phases = js["counseling_phases"]
            
            phase_names = {
                "initial_phase": ("🟢 초기 상담 단계 (건관계 형성 & 사정)", "initial_phase"),
                "middle_phase": ("🟡 중기 상담 단계 (개입 & 작업)", "middle_phase"),
                "final_phase": ("🔴 말기 상담 단계 (종결 & 추적)", "final_phase"),
            }
            
            tabs = st.tabs([name[0] for name in phase_names.values()])
            
            for tab, (phase_label, phase_key) in zip(tabs, phase_names.values()):
                with tab:
                    if phase_key in phases:
                        phase_data = phases[phase_key]
                        if "focus" in phase_data:
                            st.markdown(f"**초점:** {phase_data['focus']}")
                        if "strategies" in phase_data:
                            st.markdown("**추천 전략:**")
                            for strategy in phase_data["strategies"]:
                                st.markdown(f"- {strategy}")

        st.divider()

        # Red Flags
        if "red_flags" in js:
            st.subheader("⚠️ 주의사항 (Red Flags)")
            for rf in js["red_flags"]:
                st.markdown(f"- {rf}")

        # Recommended Questions
        if "questions" in js:
            st.subheader("❓ 추천 질문")
            for q in js["questions"]:
                st.info(q)

        # Recommended Strategies
        if "recommended_strategies" in js:
            st.subheader("💡 권장 상담 전략")
            for strategy in js["recommended_strategies"]:
                st.markdown(f"- {strategy}")

        st.divider()


if __name__ == "__main__":
    main()
