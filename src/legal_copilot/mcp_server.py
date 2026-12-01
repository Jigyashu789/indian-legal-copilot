"""MCP server: lets Claude, Cursor or any MCP client call the copilot as a tool.

The pitch: general assistants get Indian law wrong after the 2024 change; with this server they
can look up verified, cited answers instead of guessing.

    pip install -e ".[mcp]"
    python -m legal_copilot.mcp_server          # stdio transport

Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"indian-law": {"command": "python",
                                    "args": ["-m", "legal_copilot.mcp_server"],
                                    "env": {"LLM_API_KEY": "..."}}}}
"""

from __future__ import annotations

from functools import lru_cache

from legal_copilot.service import CopilotService


@lru_cache(maxsize=1)
def get_service() -> CopilotService:
    from legal_copilot.pipeline import build_pipeline

    return CopilotService(build_pipeline())


# Plain functions (unit-testable); registered as MCP tools below.


def ask_indian_law(question: str, service: CopilotService | None = None) -> dict:
    """Answer a question about Indian criminal law (BNS, BNSS, BSA) or the Constitution, citing
    the exact sections used. Refuses when the statutes don't support an answer.
    Accepts English, Hindi or Hinglish. Understands old IPC/CrPC/Evidence Act numbers."""
    ans = (service or get_service()).ask(question)
    return {
        "status": ans.status.value,
        "answer": ans.answer,
        "citations": [{"key": c.key, "title": c.title, "text": c.snippet} for c in ans.citations],
        "old_to_new_mappings": [m.model_dump() for m in ans.mappings],
        "offence_classification": [c.summary for c in ans.offence_cards],
        "text_as_on": ans.as_on,
        "disclaimer": ans.disclaimer,
    }


def lookup_section(act: str, number: str, service: CopilotService | None = None) -> dict:
    """Return the full text of one provision, e.g. act='BNS', number='103' or act='COI',
    number='21'. Act codes: BNS, BNSS, BSA, COI (Constitution), IPC, CRPC, IEA."""
    sec = (service or get_service()).section(act, number)
    return sec or {"error": f"{act} {number} not found"}


def convert_old_sections(text: str, service: CopilotService | None = None) -> dict:
    """Find every IPC / CrPC / Indian Evidence Act reference in a document (FIR, chargesheet,
    judgment) and give its BNS / BNSS / BSA equivalent. Deterministic, from the mapping table."""
    return (service or get_service()).convert(text)


def compare_old_and_new(
    old_act: str, old_number: str, service: CopilotService | None = None
) -> dict:
    """Show what changed between an old provision (e.g. IPC 420) and its replacement."""
    res = (service or get_service()).compare(old_act, old_number)
    if res is None:
        return {"error": "Comparison not available for this section"}
    res.pop("diff_html", None)
    return res


def offence_classification(bns_section: str, service: CopilotService | None = None) -> list:
    """Official classification of a BNS offence from the BNSS First Schedule: punishment,
    cognizable or not, bailable or not, and which court tries it."""
    return (service or get_service()).offence(bns_section)


TOOLS = [
    ask_indian_law,
    lookup_section,
    convert_old_sections,
    compare_old_and_new,
    offence_classification,
]


def build_server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("indian-legal-copilot")
    for fn in TOOLS:
        # Wrap so the MCP schema exposes only the user-facing parameters.
        server.tool(name=fn.__name__, description=fn.__doc__)(_public(fn))
    return server


def _public(fn):
    import functools
    import inspect

    sig = inspect.signature(fn)
    params = [p for name, p in sig.parameters.items() if name != "service"]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper.__signature__ = sig.replace(parameters=params)
    wrapper.__annotations__ = {k: v for k, v in fn.__annotations__.items() if k != "service"}
    return wrapper


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
