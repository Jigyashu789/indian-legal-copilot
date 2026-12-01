"""Gradio UI (used for the free Hugging Face Space).  Run locally:  python app/gradio_app.py"""

from __future__ import annotations

import gradio as gr

from legal_copilot.models import AnswerStatus
from legal_copilot.pipeline import build_pipeline
from legal_copilot.service import CopilotService

try:
    SERVICE = CopilotService(build_pipeline())
except RuntimeError:  # no LLM key: everything except generated answers still works
    SERVICE = CopilotService(build_pipeline(with_llm=False))

YES_NO = {True: "Yes", False: "No", None: "–"}
EXAMPLES = [
    "IPC 302 is now which section in BNS, and what is the punishment?",
    "Someone grabs a woman's gold chain and runs away. Which offence is this?",
    "Within how many hours must an arrested person be produced before a magistrate?",
    "Is an electronic record admissible as evidence?",
    "Can a woman be arrested after sunset?",
    "dahej se maut ki saza kya hai?",
]
SAMPLE_FIR = (
    "FIR No. 112/2023, P.S. Civil Lines. A case was registered u/s 302/34 IPC against the "
    "accused. Offences u/s 379 IPC and 420 IPC were added later. Cruelty u/s 498A IPC is also "
    "alleged."
)
STATS = SERVICE.stats()


def _sections_md(sections: list[dict], limit: int = 4) -> str:
    out = []
    for s in sections[:limit]:
        body = s["text"] if len(s["text"]) < 1500 else s["text"][:1500] + " …"
        out.append(f"#### {s['key']} — {s['title']}\n_{s['act']}_\n\n{body}")
    return "\n\n".join(out)


def _mappings_md(mappings: list[dict]) -> str:
    rows = []
    for m in mappings:
        badge = "verified" if m["verified"] else "⚠️ mapping not yet verified"
        rows.append(
            f"**{m['old_act']} s.{m['old_section']} → {m['new_act']} s.{m['new_section']}** "
            f"· {m['subject']} · _{badge}_"
        )
    return "\n\n".join(rows)


def ask(question: str) -> tuple[str, str]:
    question = (question or "").strip()
    if len(question) < 3:
        return "Please type a question.", ""
    if SERVICE.llm_available:
        try:
            ans = SERVICE.ask(question)
        except Exception:
            ans = None
        if ans is not None:
            parts = [_mappings_md([m.model_dump() for m in ans.mappings])]
            if ans.status == AnswerStatus.REFUSED:
                parts.append(f"⚠️ {ans.answer}")
            else:
                parts.append(ans.answer)
            for c in ans.offence_cards:
                parts.append(
                    f"> **BNS {c.section}**: cognizable **{YES_NO[c.cognizable]}** · bailable "
                    f"**{YES_NO[c.bailable]}** · triable by **{c.triable_by}** "
                    f"_(BNSS First Schedule)_"
                )
            versions = ", ".join(f"{k} as on {v}" for k, v in ans.as_on.items())
            meta = f"{ans.latency_ms.get('total', 0):.0f} ms"
            if versions:
                meta += f" · text version: {versions}"
            parts.append(f"<sub>{meta} · {ans.disclaimer}</sub>")
            sources = "\n\n".join(
                f"#### {c.key} — {c.title}\n_{c.act_name}_\n\n{c.snippet}" for c in ans.citations
            )
            return "\n\n".join(p for p in parts if p), sources
        note = "The language model is unavailable right now"
    else:
        note = "Answer generation is off (no LLM key configured)"
    note += "; showing the most relevant provisions."
    res = SERVICE.search(question)
    if not res["sufficient"]:
        return f"🔎 {note}\n\nNo sufficiently relevant provision found.", ""
    return f"🔎 {note}\n\n{_mappings_md(res['mappings'])}", _sections_md(res["sections"])


def convert(text: str) -> tuple[str, list[list], str]:
    res = SERVICE.convert(text or "")
    s = res["stats"]
    summary = (
        f"**{s['mapped']}** mapped · **{s['unmapped']}** without a mapping yet · "
        f"**{s['current']}** already cite the new codes"
    )
    rows = [
        [
            r["original"],
            r["new_ref"] or "–",
            r["subject"] or r["new_title"] or "–",
            r["status"],
            "yes" if r["verified"] else ("no" if r["status"] == "mapped" else ""),
            r["occurrences"],
        ]
        for r in res["refs"]
    ]
    return summary, rows, res["annotated_text"]


def compare(old_act: str, number: str) -> tuple[str, str]:
    res = SERVICE.compare(old_act, (number or "").strip())
    if res is None:
        return (
            (
                "Comparison not available: the mapping or the old code's text is not loaded "
                "(add the IPC/CrPC PDFs to enable it)."
            ),
            "",
        )
    changes = (
        "\n".join(f"- ~~{c['old'] or '∅'}~~ → **{c['new'] or '∅'}**" for c in res["key_changes"])
        or "_No changes in numbers or penalties._"
    )
    head = f"**{res['mapping_note']}** · text similarity {res['similarity']:.0%}\n\n{changes}"
    return head, res["diff_html"]


def offence(number: str) -> str:
    cards = SERVICE.offence((number or "").strip())
    if not cards:
        return f"No entry for BNS {number} in the BNSS First Schedule."
    out = []
    for c in cards:
        out.append(
            f"### BNS {c['section']} — {c['offence']}\n"
            f"| Cognizable | Bailable | Triable by |\n|---|---|---|\n"
            f"| {YES_NO[c['cognizable']]} | {YES_NO[c['bailable']]} | {c['triable_by']} |\n\n"
            f"**Punishment:** {c['punishment']}\n\n<sub>Source: {c['source']}</sub>"
        )
    return "\n\n".join(out)


with gr.Blocks(title="Indian Legal Copilot") as demo:
    gr.Markdown(
        "# ⚖️ Indian Legal Copilot\n"
        "Cited answers from the text of the **BNS, BNSS, BSA** and the **Constitution**, built "
        "for India's 2024 criminal-law transition. Every citation is checked against the "
        "retrieved statute text; weak evidence means a refusal, not a guess. "
        f"Index: {STATS['sections']} provisions · "
        f"{STATS['offence_cards']} offence classifications. "
        "[Code, architecture & evaluation](https://github.com/Jigyashu789/indian-legal-copilot)"
        "\n\n<sub>General legal information from statute text, not legal advice.</sub>"
    )
    with gr.Tab("💬 Ask"):
        q = gr.Textbox(label="Question (English, हिन्दी or Hinglish)", lines=2)
        gr.Examples(EXAMPLES, inputs=q)
        btn = gr.Button("Ask", variant="primary")
        answer = gr.Markdown()
        with gr.Accordion("Sources", open=False):
            sources = gr.Markdown()
        btn.click(ask, q, [answer, sources])
        q.submit(ask, q, [answer, sources])
    with gr.Tab("📄 Convert FIR / document"):
        gr.Markdown(
            "Paste an FIR, chargesheet or judgment. Every IPC / CrPC / Evidence Act "
            "reference is mapped to BNS / BNSS / BSA. Deterministic; nothing generated."
        )
        doc = gr.Textbox(value=SAMPLE_FIR, lines=6, label="Document text")
        cbtn = gr.Button("Convert references", variant="primary")
        csum = gr.Markdown()
        ctable = gr.Dataframe(
            headers=["found", "new equivalent", "subject", "status", "verified", "times"],
            wrap=True,
        )
        cann = gr.Textbox(label="Annotated document", lines=6)
        cbtn.click(convert, doc, [csum, ctable, cann])
    with gr.Tab("🔀 Old vs new"):
        with gr.Row():
            act = gr.Dropdown(["IPC", "CRPC", "IEA"], value="IPC", label="Old code")
            num = gr.Textbox(value="420", label="Section")
        dbtn = gr.Button("Compare", variant="primary")
        dhead = gr.Markdown()
        ddiff = gr.HTML()
        dbtn.click(compare, [act, num], [dhead, ddiff])
    with gr.Tab("🗂️ Offence card"):
        onum = gr.Textbox(value="103", label="BNS section")
        obtn = gr.Button("Show classification", variant="primary")
        oout = gr.Markdown()
        obtn.click(offence, onum, oout)

if __name__ == "__main__":
    demo.launch()
