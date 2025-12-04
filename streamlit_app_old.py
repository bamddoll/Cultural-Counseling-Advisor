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
summary, risk_level, risk_justification, cultural_lens, red_flags, questions, recommended_strategies, recommended_immediate_actions, follow_up_questions

톤은 전문적이고 객관적이며 지지적이어야 한다. 추정일 경우 '가능성' 또는 '추정'이라는 표현을 사용하라.

긴급 규칙:
- risks.home_country_crisis가 true이거나 risks.discrimination_experience가 true이면 최소 risk_level을 'medium'으로 설정하라.
- risk_level이 'high'라면 즉시 취해야 할 1-3단계 권고를 포함하라.

응답 길이는 JSON 포함 300~600단어 권장.
"""


# 추가: Hofstede 지침 포함
SYSTEM_PROMPT += "\nHofstede의 문화 차원 이론(Power Distance, Individualism vs Collectivism, Masculinity vs Femininity, Uncertainty Avoidance, Long-Term Orientation, Indulgence)을 분석과 최종 리포트 작성에 활용하라.\n"
SYSTEM_PROMPT += "각 차원에 대해 해당 내담자/문화 맥락에서의 예비 점수(0-100)를 제시하고, 그 점수가 상담 전략과 위험요인에 어떤 의미가 있는지 간단히 해석하라.\n"
SYSTEM_PROMPT += "참고 레퍼런스: https://m.blog.naver.com/kimhappie/222991317879\n"


CHATBOT_PROMPT = """
당신은 친절하고 실용적인 대화형 어시스턴트입니다. 사용자가 야식 추천을 요청하면 한국에서 구하기 쉬운 야식 3가지를 추천하고, 각 항목에 간단한 조리/주문 팁을 제공하세요. 개인정보나 API 키를 요구하거나 수집하지 마세요.
"""


def init_state():
    if "family" not in st.session_state:
        st.session_state.family = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def get_openai_client():
    if OpenAI is None:
        st.error("OpenAI SDK가 설치되어 있지 않습니다. requirements를 확인하세요.")
        st.stop()
    # 우선 환경변수에서 키를 읽고, 없으면 Streamlit 시크릿에서 확인합니다.
    key = os.getenv("OPENAI_API_KEY") or (st.secrets.get("OPENAI_API_KEY") if hasattr(st, "secrets") else None)
    if not key:
        st.error(
            "환경변수 `OPENAI_API_KEY`가 설정되어 있지 않습니다.\n\n"
            "- 로컬에서 `export OPENAI_API_KEY=\"sk-...\"`로 설정하거나\n"
            "- 또는 프로젝트에 `.streamlit/secrets.toml` 파일을 만들고 `OPENAI_API_KEY = \"sk-...\"`를 추가하세요.\n\n"
            "⚠️ 이미 키를 여기에(또는 저장소)에 노출했다면 즉시 해당 키를 폐기하고 재발급하세요."
        )
        st.stop()
    # 런타임 동안 클라이언트가 환경변수에서 읽도록 설정
    os.environ["OPENAI_API_KEY"] = key
    try:
        return OpenAI()
    except Exception as e:
        st.error(f"OpenAI 클라이언트 생성 오류: {e}")
        st.stop()


def parse_json_from_text(text: str) -> Dict[str, Any]:
    # Attempt to extract JSON block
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
    """Send combined payload (client + family + presenting_problem) to the LLM and parse JSON + raw text."""
    user_content = f"Combined payload:\n{json.dumps(payload, ensure_ascii=False)}\n\nPlease analyze and return JSON + Korean summary as instructed. Use Hofstede dimensions in the final report."
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=800,
        )
        text = resp.choices[0].message.content
    except Exception as e:
        return {"error": str(e)}

    parsed = parse_json_from_text(text)
    return {"raw": text, "json": parsed}


def call_chat(openai_client: Any, history: List[Dict[str, str]]) -> str:
    messages = [{"role": "system", "content": CHATBOT_PROMPT}]
    messages.extend(history)
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=400,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"오류: {e}"


def render_chart(collectivism: int, authority: AuthorityLevel):
    mapping = {AuthorityLevel.high: 75, AuthorityLevel.medium: 50, AuthorityLevel.low: 25}
    power = mapping.get(authority, 50)
    categories = ["집단주의", "권위 순응"]
    values = [collectivism, power]
    if PLOTLY_AVAILABLE:
        fig = go.Figure(data=[go.Bar(x=categories, y=values, marker_color=["#2b8cbe", "#f03b20"])])
        fig.update_layout(yaxis=dict(range=[0, 100]), height=350, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        df = pd.DataFrame({"value": values}, index=categories)
        st.bar_chart(df)


def build_client_from_inputs(values: Dict[str, Any]) -> Client:
    family_objs = []
    for f in st.session_state.family:
        # f may be dict or FamilyMember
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


def main():
    st.set_page_config(page_title="Multicultural Counseling Assistant", layout="wide")
    init_state()

    # Top bar: language selector (좌측 상단)
    top_left, top_right = st.columns([1, 11])
    with top_left:
        lang = st.selectbox("언어", options=["한국어", "English"], index=0)
    with top_right:
        st.title("다문화 상담 보조 어플리케이션")

    # --- Client session (내담자 세션) ---
    with st.form("client_form_top"):
        st.subheader("내담자 정보 (Client)")
        cols = st.columns(3)
        with cols[0]:
            age_options = list(range(0, 121))
            age = int(st.selectbox("나이", options=age_options, index=30))
            gender = st.selectbox("성별", options=["남성", "여성", "기타", "알수없음"], index=0)
            nationality_opt = ["우크라이나", "한국", "시리아", "예멘", "아프가니스탄", "에티오피아", "미국", "영국", "중국", "필리핀", "베트남", "기타"]
            nationality = st.selectbox("국적(출신국)", options=nationality_opt, index=0)
            if nationality == "기타":
                nationality = st.text_input("국적 입력 (기타)")
        with cols[1]:
            religion_options = ["무종교", "개신교", "가톨릭", "불교", "이슬람", "힌두교", "기타"]
            religion = st.selectbox("종교 (선택)", options=religion_options, index=0)
        with cols[2]:
            migration_reason = st.selectbox("이주 사유", options=[r.value for r in MigrationReason], index=0)
            residence_years = st.number_input("거주 기간(년)", min_value=0.0, max_value=100.0, value=1.0)

        st.subheader("현재 문제 (Presenting Problem)")
        presenting_problem = st.text_area("현재 내담자가 겪고 있는 문제를 상세히 적어주세요 (예: 증상, 기간, 사건 등)")

        st.markdown("---")
        st.subheader("문화적 지표")
        cols2 = st.columns(3)
        with cols2[0]:
            korean_proficiency = st.slider("한국어 능숙도 (0-5)", 0, 5, 3)
            native_proficiency = st.slider("모국어 능숙도 (0-5)", 0, 5, 5)
        with cols2[1]:
            collectivism_score = st.slider("집단주의 점수(0=개인주의,100=집단주의)", 0, 100, 60)
        with cols2[2]:
            authority_conformity = st.selectbox("권위 순응도", options=[a.value for a in AuthorityLevel], index=1)

        st.subheader("위험요인")
        discrimination_experience = st.checkbox("차별 경험 있음")
        home_country_crisis = st.checkbox("본국의 국가적 위기(전쟁/재해 등)")
        crisis_description = st.text_area("위기 관련 추가 설명(선택)")

        notes = st.text_area("추가 메모(선택)")

        analyze = st.form_submit_button("분석하기")

    # Conflict banner
    conflict_countries = {"우크라이나", "시리아", "예멘", "아프가니스탄", "에티오피아"}
    if nationality and (nationality.strip() in conflict_countries or home_country_crisis):
        st.markdown(
            "<div style='background-color:#ffdddd;padding:10px;border-left:6px solid #f44336'>국가적 위기 상황: 트라우마 주의</div>",
            unsafe_allow_html=True,
        )

    # --- Family session (가족 세션): 가족 관련 문항을 별도로 이동 ---
    st.markdown("---")
    st.subheader("가족 세션 (Family)")
    with st.form("family_form"):
        fam_relation = st.text_input("관계 (예: 부모, 배우자)", key="fam_relation")
        fam_age = st.number_input("가족 나이 (선택)", min_value=0, max_value=120, value=0, key="fam_age")
        fam_occupation = st.text_input("가족 직업 (선택)", key="fam_occupation")
        if st.form_submit_button("가족 추가", key="add_family"):
            fm = {"relation": fam_relation or "알수없음", "age": fam_age if fam_age > 0 else None, "occupation": fam_occupation or None}
            st.session_state.family.append(fm)

    st.write("현재 가족:")
    for i, f in enumerate(st.session_state.family):
        st.write(f"{i+1}. {f.get('relation')} / 나이: {f.get('age')} / 직업: {f.get('occupation')}")

    analysis_result: Dict[str, Any] = {}
    if analyze:
        values = {
            "age": age,
            "gender": gender,
            "nationality": nationality,
            "religion": religion,
            "migration_reason": migration_reason,
            "residence_years": residence_years,
            "korean_proficiency": korean_proficiency,
            "native_proficiency": native_proficiency,
            "collectivism_score": collectivism_score,
            "authority_conformity": authority_conformity,
            "discrimination_experience": discrimination_experience,
            "home_country_crisis": home_country_crisis,
            "crisis_description": crisis_description,
            "notes": notes,
        }

        try:
            # map Korean gender labels to enum values expected by pydantic
            gender_map = {"남성": "male", "여성": "female", "기타": "other", "알수없음": "unknown"}
            if values.get("gender") in gender_map:
                values["gender"] = gender_map[values["gender"]]
            client_obj = build_client_from_inputs(values)
        except Exception as e:
            st.error(f"입력 검증 실패: {e}")
            client_obj = None

        if client_obj:
            openai_client = get_openai_client()
            # pydantic v2: use model_dump() to get a dict instead of .json()
            client_dict = client_obj.model_dump()
            # Combine client + presenting_problem + family list for comprehensive analysis
            payload = {
                "client": client_dict,
                "presenting_problem": presenting_problem,
                "family": st.session_state.family,
            }
            analysis_result = call_analysis(openai_client, payload)

    # Dashboard view: 요약 카드
    if analysis_result.get("json"):
        js = analysis_result["json"]
        col_a, col_b, col_c = st.columns([3, 2, 3])
        with col_a:
            st.metric(label="요약", value=js.get("summary", "(요약 없음)"))
            # Presenting problem (input)
            if presenting_problem:
                st.markdown("**현재 문제(내담자 진술)**")
                st.write(presenting_problem)
        with col_b:
            risk = js.get("risk_level", "unknown")
            st.metric(label="위험 수준", value=risk.upper())
            st.write(js.get("risk_justification", ""))
        with col_c:
            actions = js.get("recommended_immediate_actions", [])
            st.write("**즉시 권고 조치**")
            for a in actions:
                st.write(f"- {a}")

        st.markdown("---")

    # Detailed tabs
    tab1, tab2 = st.tabs(["문화적 렌즈", "상담 가이드"])

    with tab1:
        st.header("문화적 렌즈")
        if analysis_result.get("json"):
            js = analysis_result["json"]
            cultural_lens_data = js.get("cultural_lens", {})
            # Handle case where cultural_lens is nested dict or flat value
            if isinstance(cultural_lens_data, dict):
                indiv = cultural_lens_data.get("individualism_vs_collectivism", {}).get("score") if cultural_lens_data else None
            else:
                indiv = None
            if indiv is None:
                indiv = collectivism_score
            auth_level = AuthorityLevel(authority_conformity)
            render_chart(int(indiv), auth_level)
            st.subheader("세부 관찰")
            st.write(js.get("cultural_lens", {}).get("notes", ""))
            st.subheader("LLM 원문(생략 가능)")
            st.text_area("LLM 원문", value=analysis_result.get("raw", ""), height=220)
        else:
            st.info("분석 결과가 없습니다. 상단에서 정보를 입력하고 '분석하기'를 눌러주세요.")

    with tab2:
        st.header("상담 가이드")
        if analysis_result.get("json"):
            js = analysis_result["json"]
            st.subheader("주의사항 (Red Flags)")
            for rf in js.get("red_flags", []):
                st.markdown(f"- {rf}")

            st.subheader("추천 질문")
            for q in js.get("questions", []):
                st.info(q)

            st.subheader("권장 전략")
            for s in js.get("recommended_strategies", []):
                st.write(f"- {s}")
        else:
            st.info("분석 결과 없음 — 상단에서 '분석하기'를 실행하세요.")


if __name__ == "__main__":
    main()
    
