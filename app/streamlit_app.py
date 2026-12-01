"""Streamlit UI.  Run:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import streamlit as st

from legal_copilot.models import AnswerStatus
from legal_copilot.pipeline import build_pipeline

st.set_page_config(page_title="Indian Legal Copilot", page_icon="⚖️", layout="wide")

EXAMPLES = [
    "IPC 302 is now which section in BNS, and what is the punishment?",
    "What is the punishment for dowry death under the Bharatiya Nyaya Sanhita?",
    "Within how many hours must an arrested person be produced before a magistrate?",
    "What does Article 21 of the Constitution guarantee?",
    "Is an electronic record admissible as evidence under the BSA?",
]


@st.cache_resource(show_spinner="Loading models and index…")
def get_pipeline():
    return build_pipeline()


st.title("⚖️ Indian Legal Copilot")
st.caption(
    "Answers from the text of BNS, BNSS, BSA and the Constitution, with checked citations. "
    "Understands old IPC / CrPC / Evidence Act section numbers."
)

with st.sidebar:
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex
    st.divider()
    show_debug = st.toggle("Show retrieval details", value=False)
    st.info("General legal information, not legal advice.", icon="ℹ️")

question = st.text_area("Your question", key="q", height=90)

if st.button("Ask", type="primary", disabled=not question.strip()):
    pipeline = get_pipeline()
    with st.spinner("Searching statutes…"):
        ans = pipeline.ask(question)

    for m in ans.mappings:
        badge = "✅ verified" if m.verified else "⚠️ unverified mapping"
        st.markdown(
            f"**{m.old_act} s.{m.old_section} → {m.new_act} s.{m.new_section}** · "
            f"{m.subject} · _{badge}_"
        )

    if ans.status == AnswerStatus.REFUSED:
        st.warning(ans.answer)
    else:
        if ans.status == AnswerStatus.UNGROUNDED:
            st.error("The model's answer had no valid citations. Treat with caution.")
        st.markdown(ans.answer)

    if ans.citations:
        st.subheader("Sources")
        for c in ans.citations:
            with st.expander(f"{c.key} — {c.title}"):
                st.caption(c.act_name)
                st.write(c.snippet)
    if ans.invalid_citations:
        st.caption(
            f"Dropped citations not found in retrieved text: {', '.join(ans.invalid_citations)}"
        )

    st.caption(
        " · ".join(f"{k}: {v:.0f} ms" for k, v in ans.latency_ms.items()) + f" · {ans.disclaimer}"
    )

    if show_debug:
        st.subheader("Retrieved chunks")
        st.dataframe(
            [
                {
                    "key": r.chunk.citation_key,
                    "title": r.chunk.title,
                    "pinned": r.pinned,
                    "bm25_rank": r.bm25_rank,
                    "dense_rank": r.dense_rank,
                    "rerank": None if r.rerank_score is None else round(r.rerank_score, 2),
                }
                for r in ans.retrieved
            ],
            use_container_width=True,
        )
