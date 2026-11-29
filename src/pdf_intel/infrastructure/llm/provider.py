"""Provider-agnostic LLM factory implementing LLMProviderPort.

Supports:
- `mock`: Deterministic tool-calling & planning adapter (zero API keys, optional fault injection
  for validating the Pydantic guardrail self-correction retry loop).
- `openai`: OpenAI Chat models via `langchain-openai`.
- `gemini`: Google Gemini models via `langchain-google-genai`.
- `ollama`: Local OpenAI-compatible Ollama endpoint via `langchain-openai`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field

from pdf_intel.core.config import Settings
from pdf_intel.core.logging import get_logger
from pdf_intel.domain.ports import LLMExtractionResult, LLMPlanResult, LLMProviderPort
from pdf_intel.domain.schemas import NavigationPlan, SearchHit, TOCSection, TokenUsage

logger = get_logger(__name__)

_RECORD_VERSION_RE = re.compile(r"Version:\s*([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)
_CODE_LINE_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,7})\b")
_APPENDIX_HEADER_RE = re.compile(r"Appendix\s+[A-Z]", re.IGNORECASE)


def _estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 characters per token)."""
    return max(1, (len(text) + 3) // 4)


def _normalize_data_type(raw: str) -> str:
    cleaned = raw.strip().upper()
    if cleaned in {"AN", "N", "D", "AMT", "CODE"}:
        return cleaned
    return "AN"


def _parse_bool_mandatory(raw: str) -> bool:
    return raw.strip().upper() in {"Y", "YES", "TRUE", "M", "MANDATORY", "1"}


def _merge_page_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _extract_codes_from_search_hits(hits: list[dict[str, Any]], appendix_name: str) -> list[str]:
    """Extract authoritative domain code values from Qdrant hybrid search results."""
    ordered_codes: list[str] = []
    seen: set[str] = set()
    skip_words = {"APPENDIX", "CODE", "LABEL", "ACTIVE", "ISO", "SEPA", "EURO", "TABLE", "PAGE"}

    for hit in hits:
        meta = hit.get("metadata", {})
        if isinstance(meta, dict):
            meta_appendix = str(meta.get("appendix", "")).strip().lower()
            if meta_appendix and meta_appendix != appendix_name.strip().lower():
                continue

        # Prefer structured field_codes metadata populated from appendix table rows
        for code in hit.get("field_codes", []):
            c = str(code).strip().upper()
            if c and c not in seen and c not in skip_words and len(c) <= 8:
                seen.add(c)
                ordered_codes.append(c)

    if ordered_codes:
        return ordered_codes

    # Fallback regex scan of hit text if metadata was sparse
    for hit in hits:
        text = str(hit.get("text", ""))
        if appendix_name.lower() not in text.lower():
            continue
        for match in _CODE_LINE_RE.findall(text):
            if match not in seen and match not in skip_words and len(match) >= 3:
                seen.add(match)
                ordered_codes.append(match)
    return ordered_codes


class MockLLMProvider:
    """Deterministic LLMProviderPort that genuinely executes TOC planning and tool calls.

    Designed for zero-API-key unit tests, integration tests, and reproducible benchmarks.
    Supports fault injection (`simulate_validation_failure` and `always_fail_validation`) to
    verify the LangGraph Pydantic self-correction loop and max-retry guardrail termination.
    """

    def __init__(
        self,
        *,
        simulate_validation_failure: bool = False,
        always_fail_validation: bool = False,
    ) -> None:
        self.simulate_validation_failure = simulate_validation_failure
        self.always_fail_validation = always_fail_validation

    async def plan_navigation(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        toc: list[TOCSection],
        total_pages: int,
    ) -> LLMPlanResult:
        toc_json = json.dumps([section.model_dump() for section in toc], ensure_ascii=False)
        flat_sections = [node for root in toc for node in root.flatten()]
        target_upper = target_record_type.upper()
        query_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z0-9_-]{3,}", query)}

        # 1. Locate exact target record layout section (prefer leaf section matching target_record_type)
        matched_record_sections: list[TOCSection] = []
        for node in flat_sections:
            haystack = f"{node.section_id} {node.title}".upper()
            if target_upper in haystack:
                matched_record_sections.append(node)

        if not matched_record_sections:
            # Score by keyword overlap if exact record_type string wasn't in TOC title
            scored: list[tuple[int, TOCSection]] = []
            for node in flat_sections:
                node_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z0-9_-]{3,}", node.title)}
                overlap = len(node_tokens & query_tokens)
                if overlap > 0 and not node.children:
                    scored.append((overlap, node))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            if scored:
                matched_record_sections = [scored[0][1]]

        # Fallback to first leaf section if TOC had minimal structure
        if not matched_record_sections and flat_sections:
            leaves = [n for n in flat_sections if not n.children]
            matched_record_sections = [leaves[0] if leaves else flat_sections[0]]

        # Keep most specific (deepest) matched record section(s)
        max_level = max(s.level for s in matched_record_sections)
        primary_sections = [s for s in matched_record_sections if s.level == max_level]

        # 2. Identify Appendix code table leaf sections for cross-reference resolution
        appendix_sections = [
            node
            for node in flat_sections
            if not node.children
            and (
                "appendix" in node.title.lower()
                or "code table" in node.title.lower()
                or node.section_id.lower().startswith("appendix")
            )
        ]

        selected = primary_sections + appendix_sections
        target_section_ids = [s.section_id for s in selected]
        raw_ranges = [
            (max(1, s.start_page), min(total_pages, s.end_page))
            for s in selected
        ]
        page_ranges = _merge_page_ranges(raw_ranges)

        cross_ref_queries: list[str] = []
        for app in appendix_sections:
            match = _APPENDIX_HEADER_RE.search(app.title)
            label = match.group(0) if match else app.title
            cross_ref_queries.append(f"{label} domain codes")

        reasoning = (
            f"TOC-first inspection matched section(s) {[s.section_id for s in primary_sections]} "
            f"for '{target_record_type}' and {len(appendix_sections)} appendix code table section(s), "
            f"selecting {sum(e - s + 1 for s, e in page_ranges)} of {total_pages} pages."
        )

        plan = NavigationPlan(
            target_sections=target_section_ids,
            page_ranges=page_ranges,
            cross_ref_queries=cross_ref_queries,
            reasoning=reasoning,
        )

        prompt_tokens = _estimate_tokens(toc_json + query + target_record_type) + 120
        completion_tokens = _estimate_tokens(plan.model_dump_json())
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        logger.info(
            "mock_llm_plan_completed",
            doc_id=doc_id,
            target_record_type=target_record_type,
            target_sections=target_section_ids,
            page_ranges=page_ranges,
            total_tokens=usage.total_tokens,
        )
        return LLMPlanResult(plan=plan, token_usage=usage)

    async def extract_record_layout(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        plan: NavigationPlan,
        total_pages: int,
        tools: dict[str, Any],
        validation_feedback: str | None,
        attempt: int,
    ) -> LLMExtractionResult:
        tool_calls_log: list[dict[str, Any]] = []
        prompt_tokens = 250 + _estimate_tokens(query + plan.model_dump_json())
        if validation_feedback:
            prompt_tokens += _estimate_tokens(validation_feedback)

        # Tool 1: Inspect TOC tree to locate primary record section page bounds
        toc_tool = tools["get_toc_tree"]
        toc_raw = str(await toc_tool.ainvoke({"doc_id": doc_id}))
        tool_calls_log.append({"tool": "get_toc_tree", "args": {"doc_id": doc_id}})
        prompt_tokens += _estimate_tokens(toc_raw)

        toc_sections = [TOCSection.model_validate(item) for item in json.loads(toc_raw)]
        flat_toc = [node for root in toc_sections for node in root.flatten()]
        primary_section_id = plan.target_sections[0]
        primary_section = next(
            (n for n in flat_toc if n.section_id == primary_section_id),
            None,
        )

        if primary_section is not None:
            rec_start, rec_end = primary_section.start_page, primary_section.end_page
        else:
            rec_start, rec_end = plan.page_ranges[0]

        # Tool 2: Read target section page header text for record version metadata
        read_tool = tools["read_page_range"]
        header_text_raw = str(
            await read_tool.ainvoke(
                {"doc_id": doc_id, "start_page": rec_start, "end_page": rec_start}
            )
        )
        tool_calls_log.append(
            {
                "tool": "read_page_range",
                "args": {"doc_id": doc_id, "start_page": rec_start, "end_page": rec_start},
            }
        )
        prompt_tokens += _estimate_tokens(header_text_raw)

        version_match = _RECORD_VERSION_RE.search(header_text_raw)
        record_version = version_match.group(1) if version_match else "1.0"

        # Tool 3: Extract stitched multi-page tables for the target section
        table_tool = tools["extract_stitched_tables"]
        tables_raw = str(
            await table_tool.ainvoke(
                {"doc_id": doc_id, "start_page": rec_start, "end_page": rec_end}
            )
        )
        tool_calls_log.append(
            {
                "tool": "extract_stitched_tables",
                "args": {"doc_id": doc_id, "start_page": rec_start, "end_page": rec_end},
            }
        )
        prompt_tokens += _estimate_tokens(tables_raw)
        extracted_tables: list[dict[str, Any]] = json.loads(tables_raw)

        # Pick the primary record layout table (matching headers containing Field Code / Offset)
        target_table: dict[str, Any] | None = None
        for tbl in extracted_tables:
            hdrs_lower = {str(h).lower() for h in tbl.get("headers", [])}
            if "field code" in hdrs_lower or "offset" in hdrs_lower:
                target_table = tbl
                break
        if target_table is None and extracted_tables:
            target_table = extracted_tables[0]

        fields: list[dict[str, Any]] = []
        referenced_appendices: set[str] = set()

        if target_table is not None:
            table_id = str(target_table["table_id"])
            section_id = str(target_table["section_id"])
            for row in target_table.get("rows", []):
                cells: dict[str, str] = row.get("cells", {})
                field_code = str(cells.get("Field Code", "")).strip().upper()
                if not field_code:
                    continue

                raw_appendix = str(cells.get("Appendix", "")).strip()
                appendix: str | None = (
                    None
                    if raw_appendix == "" or raw_appendix.lower() in {"-", "none", "n/a"}
                    else raw_appendix
                )
                if appendix is not None:
                    referenced_appendices.add(appendix)

                fields.append(
                    {
                        "field_code": field_code,
                        "field_name": str(cells.get("Field Name", field_code)).strip(),
                        "start_offset": int(str(cells.get("Offset", "0")).strip()),
                        "length": int(str(cells.get("Len", "1")).strip()),
                        "data_type": _normalize_data_type(str(cells.get("Type", "AN"))),
                        "mandatory": _parse_bool_mandatory(str(cells.get("Req", "N"))),
                        "description": str(cells.get("Description", field_code)).strip(),
                        "referenced_appendix": appendix,
                        "resolved_code_values": [],
                        "source_page": int(row.get("source_page", rec_start)),
                        "section_id": section_id,
                        "table_id": table_id,
                    }
                )

        # Tool 4: Resolve every referenced appendix via Qdrant Hybrid Search
        search_tool = tools["hybrid_search_cross_ref"]
        appendix_values: dict[str, list[str]] = {}
        for appendix_name in sorted(referenced_appendices):
            search_args = {
                "doc_id": doc_id,
                "query": f"{appendix_name} authoritative domain codes",
                "exact_code_filter": appendix_name,
            }
            hits_raw = str(await search_tool.ainvoke(search_args))
            tool_calls_log.append({"tool": "hybrid_search_cross_ref", "args": search_args})
            prompt_tokens += _estimate_tokens(hits_raw)
            hits = json.loads(hits_raw)
            appendix_values[appendix_name] = _extract_codes_from_search_hits(hits, appendix_name)

        for f in fields:
            app_ref = f.get("referenced_appendix")
            if isinstance(app_ref, str) and app_ref in appendix_values:
                f["resolved_code_values"] = list(appendix_values[app_ref])

        total_length = sum(int(f["length"]) for f in fields) if fields else 1

        # Optional deterministic fault injection to exercise the Pydantic self-correction loop
        should_inject_fault = self.always_fail_validation or (
            self.simulate_validation_failure and attempt == 1 and validation_feedback is None
        )
        if should_inject_fault and len(fields) >= 3:
            # Inject 3 distinct domain violations that the guardrail catches and reports
            fields[1]["start_offset"] = int(fields[1]["start_offset"]) + 4  # offset gap
            total_length += 7  # total_length mismatch
            for f in fields:
                if f.get("referenced_appendix") is not None:
                    f["resolved_code_values"] = []  # unresolved cross-reference
                    break
            logger.warning(
                "mock_llm_injected_validation_fault",
                doc_id=doc_id,
                attempt=attempt,
                always_fail=self.always_fail_validation,
            )

        candidate_payload: dict[str, Any] = {
            "document_id": doc_id,
            "record_type": target_record_type,
            "record_version": record_version,
            "total_length": total_length,
            "document_total_pages": total_pages,
            "fields": fields,
            "validation_attempts": attempt,
            "audit_trace": [],
        }

        completion_tokens = _estimate_tokens(json.dumps(candidate_payload))
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return LLMExtractionResult(
            candidate_payload=candidate_payload,
            token_usage=usage,
            tool_calls_log=tool_calls_log,
        )


class LangChainLLMProvider:
    """Live provider-agnostic LangChain adapter (OpenAI / Gemini / Ollama)."""

    def __init__(self, chat_model: Any, *, max_tool_rounds: int = 8) -> None:
        self._model = chat_model
        self._max_tool_rounds = max_tool_rounds

    @staticmethod
    def _extract_usage(message: Any, prompt_fallback: str, completion_fallback: str) -> TokenUsage:
        meta = getattr(message, "usage_metadata", None)
        if isinstance(meta, dict):
            p = int(meta.get("input_tokens", 0))
            c = int(meta.get("output_tokens", 0))
            t = int(meta.get("total_tokens", p + c))
            if t > 0:
                return TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=t)
        p = _estimate_tokens(prompt_fallback)
        c = _estimate_tokens(completion_fallback)
        return TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)

    @staticmethod
    def _parse_json_payload(content: str) -> dict[str, Any]:
        cleaned = content.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Extractor LLM did not return a JSON object.")
        return data

    async def plan_navigation(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        toc: list[TOCSection],
        total_pages: int,
    ) -> LLMPlanResult:
        toc_json = json.dumps([s.model_dump() for s in toc], indent=2)
        system_prompt = (
            "You are a Principal Banking Systems Analyst. Inspect ONLY the PDF Table of Contents "
            "JSON below and produce a minimal NavigationPlan identifying exact section IDs and "
            "inclusive page_ranges needed to extract the requested record layout and any "
            "cross-referenced domain code appendices. Never include unrelated prose chapters."
        )
        human_prompt = (
            f"Document ID: {doc_id} (total_pages={total_pages})\n"
            f"Target Record Type: {target_record_type}\n"
            f"User Query: {query}\n\n"
            f"TOC JSON:\n{toc_json}"
        )
        structured_llm = self._model.with_structured_output(NavigationPlan)
        plan: NavigationPlan = await structured_llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        usage = self._extract_usage(plan, system_prompt + human_prompt, plan.model_dump_json())
        return LLMPlanResult(plan=plan, token_usage=usage)

    async def extract_record_layout(
        self,
        *,
        doc_id: str,
        target_record_type: str,
        query: str,
        plan: NavigationPlan,
        total_pages: int,
        tools: dict[str, Any],
        validation_feedback: str | None,
        attempt: int,
    ) -> LLMExtractionResult:
        tool_list = list(tools.values())
        bound_model = self._model.bind_tools(tool_list)

        system_prompt = (
            "You are a precision technical specification extractor. Use the provided tools "
            "(`get_toc_tree`, `read_page_range`, `extract_stitched_tables`, `hybrid_search_cross_ref`) "
            "to inspect ONLY the planned sections and resolve every Appendix cross-reference. "
            "Never fabricate field codes or offsets. When done, respond with ONLY a JSON object "
            "matching the RecordLayoutContract schema: document_id, record_type, record_version, "
            "total_length, document_total_pages, fields (field_code, field_name, start_offset, "
            "length, data_type, mandatory, description, referenced_appendix, resolved_code_values, "
            "source_page, section_id, table_id), validation_attempts, audit_trace."
        )
        user_msg = (
            f"Extract RecordLayoutContract for doc_id='{doc_id}', "
            f"record_type='{target_record_type}', total_pages={total_pages}, attempt={attempt}.\n"
            f"Query: {query}\n"
            f"NavigationPlan: {plan.model_dump_json()}"
        )
        if validation_feedback:
            user_msg += f"\n\nPREVIOUS VALIDATION ERRORS TO REPAIR:\n{validation_feedback}"

        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_msg),
        ]
        tool_calls_log: list[dict[str, Any]] = []
        prompt_sum = 0
        completion_sum = 0
        final_text = ""

        for _ in range(self._max_tool_rounds):
            response: AIMessage = await bound_model.ainvoke(messages)
            messages.append(response)
            usage = self._extract_usage(
                response,
                str(messages[-2].content),
                str(response.content),
            )
            prompt_sum += usage.prompt_tokens
            completion_sum += usage.completion_tokens

            requested_calls = getattr(response, "tool_calls", None) or []
            if not requested_calls:
                final_text = str(response.content)
                break

            for call in requested_calls:
                tool_name = str(call["name"])
                tool_args = dict(call.get("args", {}))
                call_id = str(call.get("id", tool_name))
                tool_calls_log.append({"tool": tool_name, "args": tool_args})
                tool_obj = tools.get(tool_name)
                if tool_obj is None:
                    tool_output = json.dumps({"error": f"Unknown tool '{tool_name}'"})
                else:
                    tool_output = str(await tool_obj.ainvoke(tool_args))
                messages.append(ToolMessage(content=tool_output, tool_call_id=call_id))

        candidate_payload = self._parse_json_payload(final_text)
        candidate_payload.setdefault("document_id", doc_id)
        candidate_payload.setdefault("record_type", target_record_type)
        candidate_payload.setdefault("document_total_pages", total_pages)
        candidate_payload["validation_attempts"] = attempt
        candidate_payload.setdefault("audit_trace", [])

        return LLMExtractionResult(
            candidate_payload=candidate_payload,
            token_usage=TokenUsage(
                prompt_tokens=prompt_sum,
                completion_tokens=completion_sum,
                total_tokens=prompt_sum + completion_sum,
            ),
            tool_calls_log=tool_calls_log,
        )


def create_llm_provider(
    settings: Settings,
    *,
    simulate_validation_failure: bool = False,
    always_fail_validation: bool = False,
) -> LLMProviderPort:
    """Provider-agnostic factory returning an LLMProviderPort implementation."""
    if settings.llm_provider == "mock":
        return MockLLMProvider(
            simulate_validation_failure=simulate_validation_failure,
            always_fail_validation=always_fail_validation,
        )

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        openai_model: Any = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,  # type: ignore[arg-type]
            temperature=0.0,
        )
        return LangChainLLMProvider(openai_model)

    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        gemini_model: Any = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.0,
        )
        return LangChainLLMProvider(gemini_model)

    if settings.llm_provider == "ollama":
        from langchain_openai import ChatOpenAI

        ollama_model: Any = ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            api_key="ollama",  # type: ignore[arg-type]
            temperature=0.0,
        )
        return LangChainLLMProvider(ollama_model)

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


class RuntimeLLMConfig(BaseModel):
    """Per-request LLM runtime override supplied optionally from the Web UI (never persisted)."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(
        default="mock",
        pattern=r"^(mock|mock_self_heal|openai|gemini|ollama)$",
    )
    model: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    ollama_base_url: str | None = None


def create_runtime_llm_provider(
    settings: Settings,
    runtime_config: RuntimeLLMConfig,
) -> LLMProviderPort:
    """Create a request-scoped LLMProviderPort without mutating global Settings."""
    if runtime_config.provider == "mock":
        return MockLLMProvider(simulate_validation_failure=False)
    if runtime_config.provider == "mock_self_heal":
        return MockLLMProvider(simulate_validation_failure=True)

    override_settings = settings.model_copy(
        update={
            "llm_provider": runtime_config.provider,
            "llm_model": runtime_config.model or settings.llm_model,
            "openai_api_key": (
                runtime_config.api_key
                if runtime_config.provider == "openai" and runtime_config.api_key
                else settings.openai_api_key
            ),
            "gemini_api_key": (
                runtime_config.api_key
                if runtime_config.provider == "gemini" and runtime_config.api_key
                else settings.gemini_api_key
            ),
            "ollama_base_url": runtime_config.ollama_base_url or settings.ollama_base_url,
        }
    )
    return create_llm_provider(override_settings)


async def synthesize_grounded_answer(
    *,
    query: str,
    hits: list[SearchHit],
    settings: Settings,
    runtime_config: RuntimeLLMConfig | None = None,
) -> tuple[str, str]:
    """Synthesize a grounded answer citing exact pages & sections from Hybrid RRF search hits."""
    if not hits:
        return (
            "Nessun passaggio pertinente trovato nell'intervallo di pagine selezionato. "
            "Prova ad ampliare la sezione o a rimuovere il filtro codice esatto.",
            "extractive",
        )

    provider_name = runtime_config.provider if runtime_config is not None else settings.llm_provider
    if provider_name in {"mock", "mock_self_heal"}:
        top_hits = hits[:4]
        bullet_lines: list[str] = [
            f"Risposta estratta dai {len(top_hits)} passaggi più rilevanti (Qdrant Hybrid Dense+Sparse RRF):"
        ]
        for idx, hit in enumerate(top_hits, start=1):
            snippet = " ".join(hit.text.split())
            if len(snippet) > 260:
                snippet = f"{snippet[:257]}..."
            bullet_lines.append(
                f"{idx}. [Pag. {hit.page_number}, §{hit.section_id}, {hit.content_type}] {snippet}"
            )
        return "\n".join(bullet_lines), "deterministic-extractive"

    # Use live LLM (OpenAI / Gemini / Ollama) grounded exclusively on retrieved passages
    context_blocks = "\n\n".join(
        f"[Source {i} | Page {h.page_number} | Section {h.section_id} | Type {h.content_type}]\n{h.text}"
        for i, h in enumerate(hits[:6], start=1)
    )
    system_prompt = (
        "You are a precise enterprise PDF analyst. Answer the user's question using ONLY "
        "the retrieved sources below. Always cite page numbers and section IDs in brackets "
        "(e.g. [Page 51, §3.1]). Never fabricate values or codes not present in the sources. "
        "Reply in the same language as the user's question."
    )
    human_prompt = f"Question: {query}\n\nRetrieved Sources:\n{context_blocks}"

    effective_cfg = runtime_config or RuntimeLLMConfig(provider=settings.llm_provider)
    adapter = create_runtime_llm_provider(settings, effective_cfg)
    if isinstance(adapter, LangChainLLMProvider):
        response: AIMessage = await adapter._model.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        return str(response.content), f"{provider_name}:{effective_cfg.model or settings.llm_model}"

    return context_blocks[:600], "deterministic-extractive"
