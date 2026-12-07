import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000/ask"
SEARCH_MODES = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid"
}

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓", layout="centered")
st.title("CampusHelp AI")
st.write("Ask questions about the NITK Academic and Hostel Rulebook learning edition. Answers in retrieval modes are grounded only in the retrieved handbook chunks.")
st.warning("This handbook is a learning edition, not an official NITK publication. Check current Institute and Hostels Office notices before making real decisions.")
search_label = st.radio("Search Mode", list(SEARCH_MODES), horizontal=False)
question = st.text_area("Your question", placeholder="For example: What is the minimum attendance required to appear in the end-semester examination?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Enter a question before selecting Ask.")
    else:
        payload = {"query": question.strip(), "search_mode": SEARCH_MODES[search_label]}
        with st.spinner("CampusHelp AI is preparing an answer..."):
            try:
                response = requests.post(BACKEND_URL, json=payload, timeout=180)
                response.raise_for_status()
                result = response.json()
                st.session_state["campushelp_answer"] = result.get("answer", "")
                st.session_state["campushelp_sources"] = result.get("sources", [])
                st.session_state["campushelp_error"] = ""
            except requests.RequestException as error:
                st.session_state["campushelp_error"] = str(error)
                st.session_state["campushelp_answer"] = ""
                st.session_state["campushelp_sources"] = []
        if st.session_state.get("campushelp_error"):
            st.error(f"Backend request failed: {st.session_state['campushelp_error']}")

if st.session_state.get("campushelp_answer"):
    st.subheader("LLM's Answer")
    st.markdown(st.session_state["campushelp_answer"])
    with st.expander("View Retrieved Sources"):
        sources = st.session_state.get("campushelp_sources", [])
        if sources:
            for source in sources:
                st.markdown(f"**{source['id']}**")
                st.write(source["text"])
        else:
            st.write("No sources were retrieved in No RAG mode.")
