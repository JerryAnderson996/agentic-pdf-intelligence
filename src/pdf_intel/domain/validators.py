"""Deterministic domain validation rules and LLM repair diff formatting."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError, ValidationInfo

if TYPE_CHECKING:
    from pdf_intel.domain.schemas import RecordLayoutContract


def check_unique_field_codes(contract: RecordLayoutContract) -> list[str]:
    """Ensure every field_code appears at most once within a record layout."""
    counts = Counter(field.field_code for field in contract.fields)
    duplicates = sorted(code for code, count in counts.items() if count > 1)
    if not duplicates:
        return []
    return [
        f"Duplicate field_code(s) detected: {', '.join(duplicates)}. "
        "Each field_code must be unique within a record layout."
    ]


def check_contiguous_offsets_and_length(contract: RecordLayoutContract) -> list[str]:
    """Enforce contiguous 0-based byte offsets and exact total_length equality."""
    errors: list[str] = []
    fields = contract.fields

    if fields[0].start_offset != 0:
        errors.append(
            f"First field '{fields[0].field_code}' must start at byte offset 0, "
            f"got start_offset={fields[0].start_offset}."
        )

    for idx in range(len(fields) - 1):
        current = fields[idx]
        nxt = fields[idx + 1]
        expected_next = current.start_offset + current.length
        if expected_next != nxt.start_offset:
            gap = nxt.start_offset - expected_next
            relation = f"gap of {gap} byte(s)" if gap > 0 else f"overlap of {-gap} byte(s)"
            errors.append(
                f"Non-contiguous offset between '{current.field_code}' "
                f"(start={current.start_offset}, length={current.length}, end={expected_next}) "
                f"and '{nxt.field_code}' (start={nxt.start_offset}): {relation}."
            )

    computed_total = sum(field.length for field in fields)
    if computed_total != contract.total_length:
        errors.append(
            f"Sum of field lengths ({computed_total}) does not match "
            f"declared total_length ({contract.total_length})."
        )

    return errors


def check_page_provenance_bounds(
    contract: RecordLayoutContract,
    max_pages: int | None,
) -> list[str]:
    """Verify every extracted field references a valid page within document bounds."""
    errors: list[str] = []
    for field in contract.fields:
        if field.source_page < 1:
            errors.append(
                f"Field '{field.field_code}' has invalid source_page={field.source_page} "
                "(must be >= 1)."
            )
        elif max_pages is not None and field.source_page > max_pages:
            errors.append(
                f"Field '{field.field_code}' cites source_page={field.source_page}, "
                f"which exceeds document total pages ({max_pages})."
            )
    return errors


def check_appendix_cross_references(contract: RecordLayoutContract) -> list[str]:
    """Require non-empty resolved_code_values whenever referenced_appendix is set."""
    errors: list[str] = []
    for field in contract.fields:
        if field.referenced_appendix is not None:
            valid_values = [val.strip() for val in field.resolved_code_values if val.strip()]
            if not valid_values:
                errors.append(
                    f"Field '{field.field_code}' references '{field.referenced_appendix}' "
                    "but has empty resolved_code_values. Resolve the domain codes via "
                    "hybrid_search_cross_ref before submitting."
                )
    return errors


def validate_record_layout_invariants(
    contract: RecordLayoutContract,
    info: ValidationInfo,
) -> list[str]:
    """Run all deterministic RecordLayoutContract invariants and collect every violation."""
    context: dict[str, Any] = info.context if isinstance(info.context, dict) else {}
    context_total_pages = context.get("total_pages")
    max_pages: int | None
    if isinstance(context_total_pages, int):
        max_pages = context_total_pages
    else:
        max_pages = contract.document_total_pages

    violations: list[str] = []
    violations.extend(check_unique_field_codes(contract))
    violations.extend(check_contiguous_offsets_and_length(contract))
    violations.extend(check_page_provenance_bounds(contract, max_pages=max_pages))
    violations.extend(check_appendix_cross_references(contract))
    return violations


def extract_validation_error_messages(exc: ValidationError) -> list[str]:
    """Extract clean, deduplicated human-readable violation strings from a ValidationError."""
    messages: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "record"
        msg = str(err.get("msg", "Validation error"))
        if msg.startswith("Value error, "):
            msg = msg.removeprefix("Value error, ")
        formatted = f"[{loc}] {msg}"
        if formatted not in messages:
            messages.append(formatted)
    return messages


def format_validation_errors(exc: ValidationError, attempt: int, max_retries: int) -> str:
    """Build a structured repair prompt detailing every Pydantic validation failure."""
    issues = extract_validation_error_messages(exc)
    bullet_lines = "\n".join(f"  {idx}. {issue}" for idx, issue in enumerate(issues, start=1))
    return (
        f"Pydantic RecordLayoutContract validation failed "
        f"(attempt {attempt}/{max_retries + 1}).\n"
        f"Fix ALL of the following schema/domain invariant violations and return a corrected JSON:\n"
        f"{bullet_lines}\n"
        "Requirements reminder:\n"
        "- Byte offsets must start at 0 and be strictly contiguous (field[i].start_offset + length == field[i+1].start_offset).\n"
        "- Sum of all field lengths must equal total_length.\n"
        "- Field codes must be unique and match ^[A-Z][A-Z0-9_-]{1,31}$.\n"
        "- Every field with referenced_appendix MUST include non-empty resolved_code_values.\n"
        "- Every source_page must fall within the document page bounds."
    )
