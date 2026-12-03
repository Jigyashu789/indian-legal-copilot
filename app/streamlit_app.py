"""Streamlit UI.  Run:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import streamlit as st

from legal_copilot.models import AnswerStatus
from legal_copilot.pipeline import build_pipeline
from legal_copilot.service import CopilotService

st.set_page_config(page_title="Indian Legal Copilot", page_icon="⚖️", layout="wide")

EXAMPLES = [
    "IPC 302 is now which section in BNS, and what is the punishment?",
    "Is theft a bailable offence?",
    "Within how many hours must an arrested person be produced before a magistrate?",
    "What does Article 21 of the Constitution guarantee?",
    "dahej se maut ki saza kya hai?",
    "चोरी की सज़ा क्या है?",
]
SAMPLE_FIR = (
    "FIR No. 112/2023, P.S. Civil Lines. On the complaint of the informant, a case was "
    "registered u/s 302/34 IPC against the accused. Offences u/s 379 IPC and 420 IPC were added "
    "later. The accused was arrested under section 41 of the CrPC."
)
YES_NO = {True: "Yes", False: "No", None: "–"}


@st.cache_resource(show_spinner="Loading models and index…")
def get_service() -> CopilotService:
    try:
        return CopilotService(build_pipeline())
    except RuntimeError:  # no LLM key configured: everything except generated answers works
        return CopilotService(build_pipeline(with_llm=False))


def show_search(question: str, note: str) -> None:
    res = get_service().search(question)
    st.info(note, icon="🔎")
    if not res["sufficient"]:
        st.warning("No sufficiently relevant provision found in the indexed statutes.")
        return
    for m in res["mappings"]:
        st.markdown(
            f"**{m['old_act']} s.{m['old_section']} → {m['new_act']} "
            f"s.{m['new_section']}** · {m['subject']}"
        )
    for sec in res["sections"][:4]:
        if sec["key"].startswith("BNS s."):
            for card in get_service().offence(sec["key"].split(".", 1)[1])[:2]:
                cols = st.columns(4)
                cols[0].metric("Offence", f"BNS {card['section']}")
                cols[1].metric("Cognizable", YES_NO[card["cognizable"]])
                cols[2].metric("Bailable", YES_NO[card["bailable"]])
                cols[3].metric("Triable by", card["triable_by"])
        with st.expander(f"{sec['key']} — {sec['title']}", expanded=sec["pinned"]):
            st.caption(sec["act"])
            st.write(sec["text"])


st.title("⚖️ Indian Legal Copilot")
st.caption(
    "Grounded answers from the text of BNS, BNSS, BSA and the Constitution, with checked "
    "citations. Converts old IPC / CrPC / Evidence Act references. English, हिन्दी, Hinglish."
)

with st.sidebar:
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex
    st.divider()
    show_debug = st.toggle("Show retrieval details", value=False)
    st.info("General legal information from statute text, not legal advice.", icon="ℹ️")


def render_answer(ans) -> None:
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

    for card in ans.offence_cards:
        cols = st.columns(4)
        cols[0].metric("Offence", f"BNS {card.section}")
        cols[1].metric("Cognizable", YES_NO[card.cognizable])
        cols[2].metric("Bailable", YES_NO[card.bailable])
        cols[3].metric("Triable by", card.triable_by)

    if ans.citations:
        st.subheader("Sources")
        for c in ans.citations:
            with st.expander(f"{c.key} — {c.title}"):
                st.caption(c.act_name)
                st.write(c.snippet)
    if ans.invalid_citations:
        st.caption(
            "Dropped citations not in the retrieved text: " + ", ".join(ans.invalid_citations)
        )
    versions = ", ".join(f"{k} as on {v}" for k, v in ans.as_on.items())
    st.caption(
        " · ".join(f"{k}: {v:.0f} ms" for k, v in ans.latency_ms.items())
        + (f" · Text version: {versions}" if versions else "")
        + f" · {ans.disclaimer}"
    )
    if show_debug:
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


ask_tab, convert_tab, compare_tab, offence_tab = st.tabs(
    ["💬 Ask", "📄 Convert a document", "🔀 Old vs new", "🗂️ Offence card"]
)

# --------------------------------------------------------------------------- Ask
with ask_tab:
    question = st.text_area("Your question (English, हिन्दी or Hinglish)", key="q", height=90)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        # No st.stop() here: it would halt the script and leave the other tabs empty.
        ans = None
        if not get_service().llm_available:
            show_search(
                question,
                "Answer generation is off (no LLM key configured). "
                "Showing the most relevant provisions instead.",
            )
        else:
            try:
                with st.spinner("Searching statutes…"):
                    ans = get_service().ask(question)
            except Exception:
                show_search(
                    question,
                    "The language model is unavailable right now (rate limit or "
                    "network). Showing the most relevant provisions instead.",
                )
        if ans is not None:
            render_answer(ans)

# --------------------------------------------------------------------------- Convert
with convert_tab:
    st.write(
        "Paste an FIR, chargesheet, judgment or notes. Every IPC / CrPC / Evidence Act "
        "reference is mapped to BNS / BNSS / BSA. Nothing is generated."
    )
    doc = st.text_area("Document text", value=SAMPLE_FIR, height=180)
    if st.button("Convert references", type="primary"):
        res = get_service().convert(doc)
        s = res["stats"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Mapped", s["mapped"])
        c2.metric("No mapping yet", s["unmapped"])
        c3.metric("Already new code", s["current"])
        st.dataframe(
            [
                {
                    "found": r["original"],
                    "new equivalent": r["new_ref"] or "–",
                    "subject": r["subject"] or r["new_title"] or "–",
                    "status": r["status"],
                    "verified": "✅" if r["verified"] else "⚠️" if r["status"] == "mapped" else "",
                    "times": r["occurrences"],
                }
                for r in res["refs"]
            ],
            use_container_width=True,
        )
        st.subheader("Annotated document")
        st.text(res["annotated_text"])

# --------------------------------------------------------------------------- Compare
with compare_tab:
    c1, c2 = st.columns([1, 2])
    old_act = c1.selectbox("Old code", ["IPC", "CRPC", "IEA"])
    old_num = c2.text_input("Section", value="420")
    if st.button("Compare", type="primary"):
        res = get_service().compare(old_act, old_num)
        if res is None:
            st.warning("Comparison not available: the mapping or one of the texts is missing.")
        else:
            st.markdown(f"**{res['mapping_note']}** · text similarity {res['similarity']:.0%}")
            if res["key_changes"]:
                st.subheader("Changes touching penalties or numbers")
                for ch in res["key_changes"]:
                    st.markdown(f"- ~~{ch['old'] or '∅'}~~ → **{ch['new'] or '∅'}**")
            st.subheader("Full diff")
            st.markdown(res["diff_html"], unsafe_allow_html=True)
            left, right = st.columns(2)
            left.caption(f"{res['old']['key']} — {res['old']['title']}")
            left.write(res["old"]["text"])
            right.caption(f"{res['new']['key']} — {res['new']['title']}")
            right.write(res["new"]["text"])

# --------------------------------------------------------------------------- Offence card
with offence_tab:
    num = st.text_input("BNS section", value="103")
    if st.button("Show classification", type="primary"):
        cards = get_service().offence(num)
        if not cards:
            st.warning(f"No entry for BNS {num} in the BNSS First Schedule.")
        for card in cards:
            st.markdown(f"#### BNS {card['section']} — {card['offence']}")
            cols = st.columns(3)
            cols[0].metric("Cognizable", YES_NO[card["cognizable"]])
            cols[1].metric("Bailable", YES_NO[card["bailable"]])
            cols[2].metric("Triable by", card["triable_by"])
            st.write(f"**Punishment:** {card['punishment']}")
            st.caption(f"Source: {card['source']}")
