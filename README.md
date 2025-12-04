# 💬 Multicultural Counseling Assistant

A Streamlit-based assistant for counselors to get culturally sensitive guidance using an LLM.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chatbot-template.streamlit.app/)

### How to run it on your own machine

1. Install the requirements

```bash
pip install -r requirements.txt
```

2. Run the app

```bash
streamlit run streamlit_app.py
```

**환경 변수 설정**
- `OPENAI_API_KEY` 환경변수가 설정되어 있지 않으면 앱이 동작하지 않습니다. 아래 옵션 중 하나를 선택하세요.
  - **로컬 환경 변수(권장 테스트 방법):** 터미널에서 아래를 실행하세요 (bash):

```bash
export OPENAI_API_KEY="sk-your-openai-key-here"
pip install -r requirements.txt
streamlit run streamlit_app.py
```

  - **Streamlit 시크릿 파일 사용 (로컬 전용):** 프로젝트 루트에 `.streamlit/secrets.toml` 파일을 만들고 아래 형식으로 추가합니다:

```toml
OPENAI_API_KEY = "sk-your-openai-key-here"
```

  - **중요:** 절대 실사용 키를 공개 리포지터리에 커밋하지 마세요. 만약 키를 여기(또는 채팅)에 복사/붙여넣어 노출했다면 OpenAI 콘솔에서 해당 키를 폐기(revoke)하고 새 키를 발급받으세요.

**Streamlit 코드 참고**
- 앱은 우선 `OPENAI_API_KEY` 환경변수를 사용하고, 없으면 `st.secrets["OPENAI_API_KEY"]`를 대체 소스로 확인합니다.
# 💬 Chatbot template

A simple Streamlit app that shows how to build a chatbot using OpenAI's GPT-3.5.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chatbot-template.streamlit.app/)

### How to run it on your own machine

1. Install the requirements

   ```
   $ pip install -r requirements.txt
   ```

2. Run the app

   ```
   $ streamlit run streamlit_app.py
   ```
