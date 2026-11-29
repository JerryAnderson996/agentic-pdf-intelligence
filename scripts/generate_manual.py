"""Synthetic Enterprise Banking Technical Specification PDF + Ground Truth Generator.

Generates a realistic multi-hundred-page SEPA / ISO 20022 core banking specification PDF
(`SEPA_Core_Spec_v2.pdf`) with:
- Proper PDF outlines/bookmarks AND a printed Table of Contents with exact page numbers.
- Multi-page fixed-width record layout tables (spanning 2-4 pages each) with `repeatRows=0`
  (intentionally omitting headers on continuation pages to validate header stitching).
- Dedicated Appendix sections containing domain code tables cross-referenced by fields.
- Exact `ground_truth.json` for automated extraction accuracy and benchmark verification.

Usage:
    uv run python scripts/generate_manual.py --pages 120 --output-dir evals/fixtures
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

DataType = Literal["AN", "N", "D", "AMT", "CODE"]


@dataclass(frozen=True)
class FieldTemplate:
    field_code: str
    field_name: str
    length: int
    data_type: DataType
    mandatory: bool
    description: str
    referenced_appendix: str | None = None


@dataclass(frozen=True)
class RecordLayoutTemplate:
    section_id: str
    record_type: str
    title: str
    record_version: str
    fields: list[FieldTemplate]


@dataclass(frozen=True)
class AppendixCodeRow:
    code: str
    label: str
    description: str
    active: str = "Y"


@dataclass(frozen=True)
class AppendixTemplate:
    section_id: str
    appendix_name: str
    title: str
    rows: list[AppendixCodeRow]


APPENDICES: list[AppendixTemplate] = [
    AppendixTemplate(
        section_id="6.1",
        appendix_name="Appendix A",
        title="Appendix A — ISO 4217 Settlement Currency Codes",
        rows=[
            AppendixCodeRow("EUR", "Euro", "Single Euro Payments Area primary settlement currency"),
            AppendixCodeRow("USD", "US Dollar", "Cross-border USD correspondent clearing currency"),
            AppendixCodeRow("GBP", "Pound Sterling", "UK clearing settlement currency"),
            AppendixCodeRow("CHF", "Swiss Franc", "Swiss SIC clearing settlement currency"),
            AppendixCodeRow("SEK", "Swedish Krona", "Nordic clearing settlement currency"),
            AppendixCodeRow("NOK", "Norwegian Krone", "Norwegian clearing settlement currency"),
            AppendixCodeRow("DKK", "Danish Krone", "Danish clearing settlement currency"),
            AppendixCodeRow("PLN", "Polish Zloty", "Central European clearing settlement currency"),
        ],
    ),
    AppendixTemplate(
        section_id="6.2",
        appendix_name="Appendix B",
        title="Appendix B — Charge Bearer & SEPA Purpose Codes",
        rows=[
            AppendixCodeRow("SLEV", "Service Level", "Following SEPA service level charge allocation"),
            AppendixCodeRow("SHAR", "Shared Charges", "Originator and beneficiary share processing fees"),
            AppendixCodeRow("DEBT", "Borne by Debtor", "All transaction fees charged to ordering party"),
            AppendixCodeRow("CRED", "Borne by Creditor", "All transaction fees charged to beneficiary"),
            AppendixCodeRow("SALA", "Salary Payment", "Payroll and employee compensation disbursement"),
            AppendixCodeRow("SUPP", "Supplier Payment", "Commercial invoice settlement to vendor"),
            AppendixCodeRow("TAXS", "Tax Settlement", "Statutory fiscal authority remittance"),
            AppendixCodeRow("PENS", "Pension Payment", "Periodic retirement benefit disbursement"),
        ],
    ),
    AppendixTemplate(
        section_id="6.3",
        appendix_name="Appendix C",
        title="Appendix C — Account Identification Type Codes",
        rows=[
            AppendixCodeRow("IBAN", "ISO 13616 IBAN", "International Bank Account Number identifier"),
            AppendixCodeRow("BBAN", "Domestic BBAN", "Basic Bank Account Number domestic format"),
            AppendixCodeRow("UPIC", "Universal Payment ID", "Universal Payment Identification Code"),
            AppendixCodeRow("CACC", "Current Account", "Standard corporate or retail checking account"),
            AppendixCodeRow("SVGS", "Savings Account", "Interest-bearing deposit savings account"),
            AppendixCodeRow("LOAN", "Loan Facility", "Credit facility settlement account"),
        ],
    ),
    AppendixTemplate(
        section_id="6.4",
        appendix_name="Appendix D",
        title="Appendix D — Direct Debit Mandate & Sequence Codes",
        rows=[
            AppendixCodeRow("FRST", "First Collection", "First direct debit under a recurrent mandate"),
            AppendixCodeRow("RCUR", "Recurrent Collection", "Subsequent direct debit collection"),
            AppendixCodeRow("OOFF", "One-Off Collection", "Single non-repeating direct debit mandate"),
            AppendixCodeRow("FNAL", "Final Collection", "Terminal collection closing a mandate"),
            AppendixCodeRow("CORE", "SEPA Core Scheme", "Consumer and business SEPA Core scheme"),
            AppendixCodeRow("B2B", "SEPA B2B Scheme", "Business-to-business restricted direct debit"),
        ],
    ),
    AppendixTemplate(
        section_id="6.5",
        appendix_name="Appendix E",
        title="Appendix E — Statement Entry Status & Booking Codes",
        rows=[
            AppendixCodeRow("BOOK", "Booked Entry", "Final posted accounting ledger entry"),
            AppendixCodeRow("PDNG", "Pending Entry", "Authorized entry awaiting end-of-day booking"),
            AppendixCodeRow("INFO", "Informational Entry", "Non-posting memo or fee advisory line"),
            AppendixCodeRow("CRDT", "Credit Indicator", "Funds credited increasing account balance"),
            AppendixCodeRow("DBIT", "Debit Indicator", "Funds debited reducing account balance"),
        ],
    ),
]


APPENDIX_CODE_MAP: dict[str, list[str]] = {
    app.appendix_name: [row.code for row in app.rows] for app in APPENDICES
}


RECORD_LAYOUTS: list[RecordLayoutTemplate] = [
    RecordLayoutTemplate(
        section_id="3.1",
        record_type="SEPA-CT-01",
        title="SEPA-CT-01 — SEPA Credit Transfer Instruction Record Layout",
        record_version="2.0",
        fields=[
            FieldTemplate("CT-REC-01", "Record Type Identifier", 10, "AN", True, "Constant record layout tag SEPA-CT-01"),
            FieldTemplate("CT-VER-02", "Layout Version", 4, "AN", True, "Semantic schema version identifier"),
            FieldTemplate("CT-MSG-03", "Message Identification", 35, "AN", True, "Unique originator point-to-point message ID"),
            FieldTemplate("CT-CRE-04", "Creation Timestamp", 14, "D", True, "UTC message creation timestamp YYYYMMDDHHMMSS"),
            FieldTemplate("CT-E2E-05", "End-To-End Identification", 35, "AN", True, "Unique end-to-end payment tracking reference"),
            FieldTemplate("CT-TXN-06", "Transaction Identification", 35, "AN", True, "Instructing bank internal transaction reference"),
            FieldTemplate("CT-UET-07", "UETR Tracking UUID", 36, "AN", True, "SWIFT gpi universally unique end-to-end reference"),
            FieldTemplate("CT-SVC-08", "Service Level Code", 4, "AN", True, "Clearing scheme indicator fixed to SEPA"),
            FieldTemplate("CT-INS-09", "Local Instrument Code", 8, "AN", False, "Optional domestic clearing sub-instrument code"),
            FieldTemplate("CT-PRIO-10", "Instruction Priority", 4, "AN", True, "Processing priority flag NORM or HIGH"),
            FieldTemplate("CT-STL-11", "Requested Execution Date", 8, "D", True, "Interbank settlement target date YYYYMMDD"),
            FieldTemplate("CT-VAL-12", "Interbank Value Date", 8, "D", True, "Confirmed clearing value date YYYYMMDD"),
            FieldTemplate("CT-CCY-13", "Settlement Currency", 3, "CODE", True, "ISO 4217 currency code for settlement", "Appendix A"),
            FieldTemplate("CT-AMT-14", "Instructed Amount", 15, "AMT", True, "Transaction amount in minor units right-aligned"),
            FieldTemplate("CT-CHG-15", "Charge Bearer Code", 4, "CODE", True, "Fee allocation rule for clearing legs", "Appendix B"),
            FieldTemplate("CT-PUR-16", "Purpose Category Code", 4, "CODE", False, "Underlying economic payment purpose code", "Appendix B"),
            FieldTemplate("CT-DBN-17", "Debtor Name", 70, "AN", True, "Full legal name of ordering customer"),
            FieldTemplate("CT-DBI-18", "Debtor Account Identifier", 34, "AN", True, "Ordering party IBAN or BBAN number"),
            FieldTemplate("CT-DBT-19", "Debtor Account Type", 4, "CODE", True, "Account classification for debtor", "Appendix C"),
            FieldTemplate("CT-DBB-20", "Debtor Agent BIC", 11, "AN", True, "Ordering financial institution ISO 9362 BIC"),
            FieldTemplate("CT-DBC-21", "Debtor Country ISO", 2, "AN", True, "ISO 3166-1 alpha-2 country of debtor"),
            FieldTemplate("CT-CRN-22", "Creditor Name", 70, "AN", True, "Full legal name of beneficiary customer"),
            FieldTemplate("CT-CRI-23", "Creditor Account Identifier", 34, "AN", True, "Beneficiary IBAN or BBAN account number"),
            FieldTemplate("CT-CRT-24", "Creditor Account Type", 4, "CODE", True, "Account classification for creditor", "Appendix C"),
            FieldTemplate("CT-CRB-25", "Creditor Agent BIC", 11, "AN", True, "Beneficiary financial institution ISO 9362 BIC"),
            FieldTemplate("CT-CRC-26", "Creditor Country ISO", 2, "AN", True, "ISO 3166-1 alpha-2 country of creditor"),
            FieldTemplate("CT-ULT-27", "Ultimate Debtor Name", 35, "AN", False, "Underlying party on whose behalf payment is made"),
            FieldTemplate("CT-ULC-28", "Ultimate Creditor Name", 35, "AN", False, "Ultimate beneficiary if distinct from creditor"),
            FieldTemplate("CT-RMT-29", "Unstructured Remittance", 140, "AN", False, "Free-text remittance narrative for beneficiary"),
            FieldTemplate("CT-REF-30", "Structured Creditor Ref", 35, "AN", False, "ISO 11649 RF creditor structured reference"),
            FieldTemplate("CT-REG-31", "Regulatory Reporting Code", 10, "AN", False, "Central bank balance-of-payments reporting code"),
            FieldTemplate("CT-BCH-32", "Batch Sequence Number", 8, "N", True, "Zero-padded sequence within clearing batch"),
            FieldTemplate("CT-AML-33", "Sanctions Screening Flag", 2, "AN", True, "Automated compliance clearance status code"),
            FieldTemplate("CT-FEE-34", "Interchange Fee Amount", 10, "AMT", False, "Assessed clearing interchange fee in minor units"),
            FieldTemplate("CT-CRC-35", "Record Checksum CRC32", 8, "AN", True, "Hexadecimal integrity checksum over payload"),
            FieldTemplate("CT-FIL-36", "Reserved Filler Padding", 12, "AN", False, "Blank space reserved for future SEPA scheme use"),
        ],
    ),
    RecordLayoutTemplate(
        section_id="3.2",
        record_type="SEPA-DD-02",
        title="SEPA-DD-02 — SEPA Direct Debit Core Collection Record Layout",
        record_version="2.0",
        fields=[
            FieldTemplate("DD-REC-01", "Record Type Identifier", 10, "AN", True, "Constant record layout tag SEPA-DD-02"),
            FieldTemplate("DD-VER-02", "Layout Version", 4, "AN", True, "Direct debit schema revision identifier"),
            FieldTemplate("DD-MSG-03", "Collection Message ID", 35, "AN", True, "Unique batch collection message reference"),
            FieldTemplate("DD-CRE-04", "Creation Timestamp", 14, "D", True, "UTC message creation timestamp YYYYMMDDHHMMSS"),
            FieldTemplate("DD-E2E-05", "End-To-End Reference", 35, "AN", True, "Creditor assigned end-to-end collection ID"),
            FieldTemplate("DD-SCH-06", "Direct Debit Scheme", 4, "CODE", True, "Applicable SEPA direct debit scheme rulebook", "Appendix D"),
            FieldTemplate("DD-SEQ-07", "Sequence Type Code", 4, "CODE", True, "Mandate lifecycle collection sequence indicator", "Appendix D"),
            FieldTemplate("DD-MND-08", "Mandate Unique ID", 35, "AN", True, "Unique identifier of signed debtor mandate"),
            FieldTemplate("DD-MDT-09", "Mandate Signature Date", 8, "D", True, "Date debtor authorized mandate YYYYMMDD"),
            FieldTemplate("DD-AMD-10", "Amendment Indicator", 1, "AN", True, "Flag indicating mandate details changed Y or N"),
            FieldTemplate("DD-COL-11", "Requested Collection Date", 8, "D", True, "Target debtor account debit date YYYYMMDD"),
            FieldTemplate("DD-CCY-12", "Collection Currency", 3, "CODE", True, "ISO 4217 currency code for collection", "Appendix A"),
            FieldTemplate("DD-AMT-13", "Collection Amount", 15, "AMT", True, "Authorized debit amount in minor currency units"),
            FieldTemplate("DD-CHG-14", "Charge Bearer Code", 4, "CODE", True, "Interbank charge allocation rule", "Appendix B"),
            FieldTemplate("DD-CID-15", "Creditor Scheme ID", 35, "AN", True, "SEPA Creditor Identifier assigned by authority"),
            FieldTemplate("DD-CRN-16", "Creditor Legal Name", 70, "AN", True, "Legal name of collecting merchant or biller"),
            FieldTemplate("DD-CRI-17", "Creditor Account IBAN", 34, "AN", True, "Settlement account for collected funds"),
            FieldTemplate("DD-CRT-18", "Creditor Account Type", 4, "CODE", True, "Account type classification for creditor", "Appendix C"),
            FieldTemplate("DD-CRB-19", "Creditor Agent BIC", 11, "AN", True, "Creditor bank ISO 9362 BIC identifier"),
            FieldTemplate("DD-DBN-20", "Debtor Legal Name", 70, "AN", True, "Full legal name of debited customer"),
            FieldTemplate("DD-DBI-21", "Debtor Account IBAN", 34, "AN", True, "Customer account to be debited"),
            FieldTemplate("DD-DBT-22", "Debtor Account Type", 4, "CODE", True, "Account type classification for debtor", "Appendix C"),
            FieldTemplate("DD-DBB-23", "Debtor Agent BIC", 11, "AN", True, "Debtor bank ISO 9362 BIC identifier"),
            FieldTemplate("DD-PUR-24", "Purpose Category Code", 4, "CODE", False, "Economic purpose classification for debit", "Appendix B"),
            FieldTemplate("DD-RMT-25", "Remittance Narrative", 140, "AN", False, "Invoice or subscription description for debtor"),
            FieldTemplate("DD-PRE-26", "Pre-Notification Date", 8, "D", False, "Date creditor sent advance debit notice"),
            FieldTemplate("DD-RET-27", "Return Window Days", 3, "N", True, "Statutory debtor refund eligibility days"),
            FieldTemplate("DD-BCH-28", "Batch Sequence Index", 8, "N", True, "Zero-padded index inside collection file"),
            FieldTemplate("DD-RTO-29", "Retry Count Indicator", 2, "N", True, "Number of prior automated collection attempts"),
            FieldTemplate("DD-RSK-30", "Fraud Risk Score", 4, "N", False, "Internal scoring indicator 0000 to 9999"),
            FieldTemplate("DD-CRC-31", "Record Checksum CRC32", 8, "AN", True, "Hexadecimal integrity checksum over record"),
            FieldTemplate("DD-FIL-32", "Reserved Filler Padding", 12, "AN", False, "Blank space reserved for future schema fields"),
        ],
    ),
    RecordLayoutTemplate(
        section_id="3.3",
        record_type="ISO-CAMT-053",
        title="ISO-CAMT-053 — Bank-to-Customer Statement Entry Layout",
        record_version="2.1",
        fields=[
            FieldTemplate("CM-REC-01", "Record Type Identifier", 12, "AN", True, "Constant record layout tag ISO-CAMT-053"),
            FieldTemplate("CM-VER-02", "Statement Version", 4, "AN", True, "CAMT.053 reconciliation schema revision"),
            FieldTemplate("CM-STM-03", "Statement Identifier", 35, "AN", True, "Unique daily bank statement identifier"),
            FieldTemplate("CM-ELC-04", "Electronic Sequence No", 6, "N", True, "Monotonic sequential statement number"),
            FieldTemplate("CM-CRE-05", "Statement Created UTC", 14, "D", True, "Timestamp statement generated YYYYMMDDHHMMSS"),
            FieldTemplate("CM-ACC-06", "Serviced Account IBAN", 34, "AN", True, "Account identifier reported by statement"),
            FieldTemplate("CM-ACT-07", "Serviced Account Type", 4, "CODE", True, "Classification of reported ledger account", "Appendix C"),
            FieldTemplate("CM-CCY-08", "Account Currency Code", 3, "CODE", True, "ISO 4217 currency of reported account", "Appendix A"),
            FieldTemplate("CM-NTR-09", "Entry Reference ID", 35, "AN", True, "Unique ledger posting entry identifier"),
            FieldTemplate("CM-STS-10", "Entry Status Code", 4, "CODE", True, "Accounting lifecycle status of entry", "Appendix E"),
            FieldTemplate("CM-IND-11", "Credit Debit Indicator", 4, "CODE", True, "Directional balance impact CRDT or DBIT", "Appendix E"),
            FieldTemplate("CM-BKD-12", "Booking Date", 8, "D", True, "General ledger booking date YYYYMMDD"),
            FieldTemplate("CM-VLD-13", "Value Date", 8, "D", True, "Interest calculation value date YYYYMMDD"),
            FieldTemplate("CM-AMT-14", "Entry Posted Amount", 15, "AMT", True, "Posted transaction amount in minor units"),
            FieldTemplate("CM-REV-15", "Reversal Indicator", 1, "AN", True, "Indicates if entry reverses prior posting Y/N"),
            FieldTemplate("CM-DOM-16", "Bank Tx Domain Code", 4, "AN", True, "ISO 20022 BTC domain code e.g. PMNT"),
            FieldTemplate("CM-FAM-17", "Bank Tx Family Code", 4, "AN", True, "ISO 20022 BTC family code e.g. RCDT"),
            FieldTemplate("CM-SUB-18", "Bank Tx SubFamily Code", 4, "AN", True, "ISO 20022 BTC sub-family code e.g. ESCT"),
            FieldTemplate("CM-E2E-19", "Related End-To-End ID", 35, "AN", False, "Original payment end-to-end reference"),
            FieldTemplate("CM-UET-20", "Related UETR UUID", 36, "AN", False, "Linked SWIFT gpi payment tracking UUID"),
            FieldTemplate("CM-CTP-21", "Counterparty Legal Name", 70, "AN", False, "Originator or beneficiary party legal name"),
            FieldTemplate("CM-CTA-22", "Counterparty Account", 34, "AN", False, "Counterparty IBAN or domestic account number"),
            FieldTemplate("CM-CTB-23", "Counterparty Agent BIC", 11, "AN", False, "Counterparty institution BIC identifier"),
            FieldTemplate("CM-CHG-24", "Associated Charge Code", 4, "CODE", False, "Charge allocation indicator if fees applied", "Appendix B"),
            FieldTemplate("CM-FEE-25", "Entry Fee Amount", 10, "AMT", False, "Fee assessed on statement entry in minor units"),
            FieldTemplate("CM-BAL-26", "Running Ledger Balance", 17, "AMT", True, "Signed account balance after posting entry"),
            FieldTemplate("CM-RMT-27", "Entry Remittance Info", 140, "AN", False, "Associated remittance text or invoice details"),
            FieldTemplate("CM-SEQ-28", "Entry Line Number", 8, "N", True, "Zero-padded entry index within statement"),
            FieldTemplate("CM-CRC-29", "Entry Checksum CRC32", 8, "AN", True, "Hexadecimal integrity checksum over entry"),
            FieldTemplate("CM-FIL-30", "Reserved Filler Padding", 10, "AN", False, "Blank space reserved for future CAMT updates"),
        ],
    ),
]


class BookmarkHeading(Flowable):
    """Renders a section heading, registers a PDF outline bookmark, and records its page."""

    def __init__(
        self,
        *,
        section_id: str,
        title: str,
        level: int,
        style: ParagraphStyle,
        tracker: dict[str, int],
        add_outline: bool = True,
    ) -> None:
        super().__init__()
        self.section_id = section_id
        self.title = title
        self.level = level
        self.tracker = tracker
        self.add_outline = add_outline
        self._paragraph = Paragraph(f"{section_id} {title}", style)
        self.width = 0.0
        self.height = 0.0

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        w, h = self._paragraph.wrap(availWidth, availHeight)
        self.width = float(w)
        self.height = float(h)
        return self.width, self.height

    def draw(self) -> None:
        page_num = int(self.canv.getPageNumber())
        self.tracker[self.section_id] = page_num
        if self.add_outline:
            key = f"sec_{self.section_id}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(
                f"{self.section_id} {self.title}",
                key,
                level=max(0, self.level - 1),
                closed=False,
            )
        self._paragraph.drawOn(self.canv, 0, 0)


class TrackedMultiPageTable(Table):
    """ReportLab Table subclass that records the exact rendered page of every field row."""

    def __init__(
        self,
        data: list[list[Any]],
        *args: Any,
        row_codes: list[str | None] | None = None,
        page_tracker: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(data, *args, **kwargs)
        self._row_codes: list[str | None] = row_codes or []
        self._page_tracker: dict[str, int] = page_tracker if page_tracker is not None else {}

    def _splitRows(self, availHeight: float, doInRowSplit: int = 0) -> list[Table]:
        parts: list[Any] = super()._splitRows(availHeight, doInRowSplit=doInRowSplit)
        if len(parts) <= 1 or not self._row_codes:
            return parts

        offset = 0
        wrapped_parts: list[Table] = []
        for idx, part in enumerate(parts):
            row_count = len(part._cellvalues)
            if idx == 0:
                codes_slice = self._row_codes[offset : offset + row_count]
                offset += row_count
            else:
                repeat = int(self.repeatRows)
                data_rows = row_count - repeat
                codes_slice = self._row_codes[:repeat] + self._row_codes[offset : offset + data_rows]
                offset += data_rows

            part._row_codes = codes_slice
            part._page_tracker = self._page_tracker
            wrapped_parts.append(part)
        return wrapped_parts

    def draw(self) -> None:
        page_num = int(self.canv.getPageNumber())
        for code in self._row_codes:
            if code is not None:
                self._page_tracker[code] = page_num
        super().draw()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ManualTitle",
            parent=base["Title"],
            fontSize=22,
            leading=28,
            spaceAfter=14,
            textColor=colors.HexColor("#0F2A47"),
        ),
        "subtitle": ParagraphStyle(
            "ManualSubtitle",
            parent=base["Heading2"],
            fontSize=12,
            leading=16,
            spaceAfter=10,
            textColor=colors.HexColor("#334E68"),
        ),
        "h1": ParagraphStyle(
            "ManualH1",
            parent=base["Heading1"],
            fontSize=15,
            leading=20,
            spaceBefore=10,
            spaceAfter=8,
            textColor=colors.HexColor("#0F2A47"),
        ),
        "h2": ParagraphStyle(
            "ManualH2",
            parent=base["Heading2"],
            fontSize=12,
            leading=16,
            spaceBefore=8,
            spaceAfter=6,
            textColor=colors.HexColor("#1D4E89"),
        ),
        "body": ParagraphStyle(
            "ManualBody",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=13.5,
            spaceAfter=6,
        ),
        "toc": ParagraphStyle(
            "ManualTOC",
            parent=base["BodyText"],
            fontName="Courier",
            fontSize=9.0,
            leading=13.0,
            spaceAfter=2,
        ),
        "cell": ParagraphStyle(
            "TableCell",
            parent=base["BodyText"],
            fontSize=7.5,
            leading=9.5,
        ),
        "header_cell": ParagraphStyle(
            "TableHeaderCell",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=9.5,
            textColor=colors.white,
        ),
    }


def _filler_paragraphs(section_label: str, page_index: int, style: ParagraphStyle) -> list[Flowable]:
    """Generate realistic banking operations/compliance prose filling approximately one page."""
    topics = [
        (
            "Clearing Window Governance & Settlement Finality",
            "Participating SEPA financial institutions MUST reconcile intraday liquidity positions "
            "prior to each TARGET2 settlement cut-off window. Batch files failing cryptographic "
            "envelope authentication or containing malformed ISO 20022 character sets are quarantined "
            "automatically by the Clearing Gateway and reported via asynchronous status acknowledgements.",
        ),
        (
            "Auditability, Non-Repudiation & Retention Controls",
            "All fixed-width interbank instruction frames, reconciliation statements, and return "
            "advisories MUST be archived in immutable WORM storage for a minimum statutory retention "
            "horizon of ten (10) years. Every downstream transformation pipeline is required to preserve "
            "byte-level traceability between source specification tables and production parser contracts.",
        ),
        (
            "Exception Routing, Duplicate Suppression & Sanctions Screening",
            "Before releasing outgoing credit transfers or direct debit collections to the European "
            "Automated Clearing House, screening engines evaluate originator, beneficiary, and ultimate "
            "party fields against consolidated EU, OFAC, and UN restrictive lists. Duplicate End-To-End "
            "identifiers detected within a rolling 30-day window trigger manual treasury escalation.",
        ),
        (
            "Operational Resilience & Schema Governance",
            "Release management committees publish versioned layout specifications at least 180 calendar "
            "days prior to mandatory scheme cutover. Automated schema validation suites verify contiguous "
            "offset framing, exact total record length invariants, and authoritative appendix code "
            "domain resolution before certifying any payment gateway build for production clearing.",
        ),
    ]
    elements: list[Flowable] = [
        Paragraph(
            f"<b>{section_label} — Operational Control Clause {page_index}.1</b>",
            style,
        ),
        Spacer(1, 3 * mm),
    ]
    for repeat in range(3):
        heading, body = topics[(page_index + repeat) % len(topics)]
        elements.append(Paragraph(f"<b>{heading} (Ref {section_label}.{page_index}.{repeat + 1})</b>", style))
        elements.append(
            Paragraph(
                f"{body} Control checkpoint ID: CTRL-{section_label.replace('.', '')}-{page_index:03d}-{repeat + 1}. "
                f"Applies across core settlement hubs, bilateral liquidity bridges, and treasury ERP connectors. "
                f"Periodic attestation verifies latency budgets, checksum consistency, and error escalation paths.",
                style,
            )
        )
        elements.append(Spacer(1, 3 * mm))
    return elements


def _make_record_table(
    layout: RecordLayoutTemplate,
    styles: dict[str, ParagraphStyle],
    row_page_tracker: dict[str, int],
) -> TrackedMultiPageTable:
    """Create a multi-page record layout table with repeatRows=0 to test header stitching."""
    headers = [
        "Field Code",
        "Field Name",
        "Offset",
        "Len",
        "Type",
        "Req",
        "Appendix",
        "Description",
    ]
    rows_data: list[list[Any]] = [
        [Paragraph(h, styles["header_cell"]) for h in headers]
    ]
    row_codes: list[str | None] = [None]

    offset = 0
    for field in layout.fields:
        appendix_text = field.referenced_appendix if field.referenced_appendix else "-"
        rows_data.append(
            [
                Paragraph(field.field_code, styles["cell"]),
                Paragraph(field.field_name, styles["cell"]),
                str(offset),
                str(field.length),
                field.data_type,
                "Y" if field.mandatory else "N",
                Paragraph(appendix_text, styles["cell"]),
                Paragraph(field.description, styles["cell"]),
            ]
        )
        row_codes.append(field.field_code)
        offset += field.length

    col_widths = [24 * mm, 32 * mm, 13 * mm, 10 * mm, 12 * mm, 9 * mm, 21 * mm, 53 * mm]
    table_style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2A47")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 1), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9FB3C8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 11),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]
    )

    return TrackedMultiPageTable(
        rows_data,
        row_codes=row_codes,
        page_tracker=row_page_tracker,
        colWidths=col_widths,
        repeatRows=0,  # Intentionally omit header on continuation pages!
        style=table_style,
    )


def _make_appendix_table(
    appendix: AppendixTemplate,
    styles: dict[str, ParagraphStyle],
) -> Table:
    headers = ["Code", "Label", "Description", "Active"]
    rows_data: list[list[Any]] = [
        [Paragraph(h, styles["header_cell"]) for h in headers]
    ]
    for row in appendix.rows:
        rows_data.append(
            [
                row.code,
                Paragraph(row.label, styles["cell"]),
                Paragraph(row.description, styles["cell"]),
                row.active,
            ]
        )

    table = Table(
        rows_data,
        colWidths=[22 * mm, 38 * mm, 98 * mm, 16 * mm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4E89")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9FB3C8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("FONTSIZE", (0, 1), (-1, -1), 8.0),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _all_toc_entries() -> list[tuple[str, str, int]]:
    entries: list[tuple[str, str, int]] = [
        ("1", "Executive Overview & ISO 20022 Scope", 1),
        ("1.1", "Regulatory Alignment & Payment Schemes", 2),
        ("2", "Transport Layer, Envelopes & Security Framing", 1),
        ("2.1", "Cryptographic Envelopes & Batch Framing", 2),
        ("3", "Core Record Layout Specifications", 1),
    ]
    for layout in RECORD_LAYOUTS:
        entries.append((layout.section_id, layout.title, 2))
    entries.extend(
        [
            ("4", "Settlement, Reconciliation & Clearing Windows", 1),
            ("4.1", "Intraday Clearing Cycles & Cut-Off Rules", 2),
            ("5", "Error Handling, SLA & Audit Controls", 1),
            ("5.1", "Exception Codes & Remediation Workflows", 2),
            ("6", "Appendices — Domain Code Tables", 1),
        ]
    )
    for app in APPENDICES:
        entries.append((app.section_id, app.title, 2))
    return entries


def _render_pdf_pass(
    output_target: str | io.BytesIO,
    *,
    target_pages: int,
    toc_page_map: dict[str, int],
    include_bookmarks: bool = True,
) -> tuple[dict[str, int], dict[str, int], int]:
    """Execute one full ReportLab layout pass, returning heading pages, field pages, and total pages."""
    styles = _build_styles()
    heading_pages: dict[str, int] = {}
    field_pages: dict[str, int] = {}
    total_pages_box = [0]

    def _on_page(canvas: Any, doc: Any) -> None:
        page_num = int(canvas.getPageNumber())
        total_pages_box[0] = max(total_pages_box[0], page_num)
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#627D98"))
        canvas.drawString(18 * mm, 12 * mm, "SEPA Core Banking Technical Specification v2.0 — CONFIDENTIAL")
        canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, f"Page {page_num}")
        canvas.restoreState()

    doc = BaseDocTemplate(
        output_target,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="SEPA Core Banking Technical Specification v2.0",
        author="Enterprise Payments Architecture Group",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="main_frame",
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_on_page)])

    # Baseline non-filler pages: Cover (1) + TOC (1) + 4 section headers (4) + 3 layouts (~9) + 5 appendices (5) = ~20 pages
    filler_budget = max(0, target_pages - 19)
    s1_filler = max(1, filler_budget // 5) if filler_budget > 0 else 0
    s2_filler = max(1, filler_budget // 4) if filler_budget > 0 else 0
    s4_filler = max(1, filler_budget // 3) if filler_budget > 0 else 0
    s5_filler = max(0, filler_budget - s1_filler - s2_filler - s4_filler)

    story: list[Flowable] = []

    # ---- Page 1: Cover ----
    story.append(Spacer(1, 35 * mm))
    story.append(Paragraph("SEPA Core Banking Technical Specification", styles["title"]))
    story.append(Paragraph("Version 2.0 — ISO 20022 Fixed-Width Interbank Record Layouts & Code Tables", styles["subtitle"]))
    story.append(Spacer(1, 10 * mm))
    story.append(
        Paragraph(
            "Authoritative interface specification covering SEPA Credit Transfer (SEPA-CT-01), "
            "SEPA Direct Debit Core (SEPA-DD-02), and Bank-to-Customer Statement Reconciliation "
            "(ISO-CAMT-053), together with normative domain code appendices and clearing SLAs.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ---- Page 2: Printed Table of Contents ----
    story.append(Paragraph("Table of Contents", styles["h1"]))
    story.append(Spacer(1, 4 * mm))
    for sec_id, title, level in _all_toc_entries():
        indent = "  " * (level - 1)
        page_str = str(toc_page_map.get(sec_id, 1))
        label = f"{indent}{sec_id} {title}"
        dots = "." * max(3, 72 - len(label) - len(page_str))
        story.append(Paragraph(f"{label} {dots} {page_str}", styles["toc"]))
    story.append(PageBreak())

    # ---- Section 1 ----
    story.append(BookmarkHeading(section_id="1", title="Executive Overview & ISO 20022 Scope", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    story.append(BookmarkHeading(section_id="1.1", title="Regulatory Alignment & Payment Schemes", level=2, style=styles["h2"], tracker=heading_pages, add_outline=include_bookmarks))
    story.extend(_filler_paragraphs("1.1", 1, styles["body"]))
    for i in range(s1_filler):
        story.append(PageBreak())
        story.extend(_filler_paragraphs("1.1", i + 2, styles["body"]))
    story.append(PageBreak())

    # ---- Section 2 ----
    story.append(BookmarkHeading(section_id="2", title="Transport Layer, Envelopes & Security Framing", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    story.append(BookmarkHeading(section_id="2.1", title="Cryptographic Envelopes & Batch Framing", level=2, style=styles["h2"], tracker=heading_pages, add_outline=include_bookmarks))
    story.extend(_filler_paragraphs("2.1", 1, styles["body"]))
    for i in range(s2_filler):
        story.append(PageBreak())
        story.extend(_filler_paragraphs("2.1", i + 2, styles["body"]))
    story.append(PageBreak())

    # ---- Section 3: Multi-Page Record Layout Specifications ----
    story.append(BookmarkHeading(section_id="3", title="Core Record Layout Specifications", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    story.append(
        Paragraph(
            "This section defines normative fixed-width record layouts. Byte offsets are 0-based "
            "and strictly contiguous. Fields referencing an Appendix MUST be validated against "
            "the corresponding domain code table in Section 6.",
            styles["body"],
        )
    )
    for layout in RECORD_LAYOUTS:
        story.append(PageBreak())
        total_len = sum(f.length for f in layout.fields)
        story.append(
            BookmarkHeading(
                section_id=layout.section_id,
                title=layout.title,
                level=2,
                style=styles["h2"],
                tracker=heading_pages,
                add_outline=include_bookmarks,
            )
        )
        story.append(
            Paragraph(
                f"<b>Record Type:</b> {layout.record_type} | "
                f"<b>Version:</b> {layout.record_version} | "
                f"<b>Total Fixed Length:</b> {total_len} bytes | "
                f"<b>Field Count:</b> {len(layout.fields)}",
                styles["body"],
            )
        )
        story.append(Spacer(1, 3 * mm))
        story.append(_make_record_table(layout, styles, field_pages))
    story.append(PageBreak())

    # ---- Section 4 ----
    story.append(BookmarkHeading(section_id="4", title="Settlement, Reconciliation & Clearing Windows", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    story.append(BookmarkHeading(section_id="4.1", title="Intraday Clearing Cycles & Cut-Off Rules", level=2, style=styles["h2"], tracker=heading_pages, add_outline=include_bookmarks))
    story.extend(_filler_paragraphs("4.1", 1, styles["body"]))
    for i in range(s4_filler):
        story.append(PageBreak())
        story.extend(_filler_paragraphs("4.1", i + 2, styles["body"]))
    story.append(PageBreak())

    # ---- Section 5 ----
    story.append(BookmarkHeading(section_id="5", title="Error Handling, SLA & Audit Controls", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    story.append(BookmarkHeading(section_id="5.1", title="Exception Codes & Remediation Workflows", level=2, style=styles["h2"], tracker=heading_pages, add_outline=include_bookmarks))
    story.extend(_filler_paragraphs("5.1", 1, styles["body"]))
    for i in range(s5_filler):
        story.append(PageBreak())
        story.extend(_filler_paragraphs("5.1", i + 2, styles["body"]))
    story.append(PageBreak())

    # ---- Section 6: Appendices ----
    story.append(BookmarkHeading(section_id="6", title="Appendices — Domain Code Tables", level=1, style=styles["h1"], tracker=heading_pages, add_outline=include_bookmarks))
    for idx, appendix in enumerate(APPENDICES):
        if idx > 0:
            story.append(PageBreak())
        story.append(
            BookmarkHeading(
                section_id=appendix.section_id,
                title=appendix.title,
                level=2,
                style=styles["h2"],
                tracker=heading_pages,
                add_outline=include_bookmarks,
            )
        )
        story.append(
            Paragraph(
                f"Authoritative code list for {appendix.appendix_name}. All record fields citing "
                f"{appendix.appendix_name} MUST resolve exclusively to active codes below.",
                styles["body"],
            )
        )
        story.append(Spacer(1, 3 * mm))
        story.append(_make_appendix_table(appendix, styles))

    doc.build(story)
    return heading_pages, field_pages, total_pages_box[0]


def generate_banking_manual(
    output_dir: Path,
    *,
    target_pages: int = 120,
    filename: str = "SEPA_Core_Spec_v2.pdf",
    include_bookmarks: bool = True,
) -> tuple[Path, Path]:
    """Generate the synthetic PDF manual and matching ground_truth.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / filename
    gt_path = output_dir / "ground_truth.json"

    # Pass 1: Measure exact heading pages into an in-memory buffer
    buffer = io.BytesIO()
    measured_headings, _, _ = _render_pdf_pass(
        buffer,
        target_pages=target_pages,
        toc_page_map={},
        include_bookmarks=include_bookmarks,
    )

    # Pass 2: Build final PDF with exact printed TOC page numbers & capture exact field pages
    final_headings, final_field_pages, total_pages = _render_pdf_pass(
        str(pdf_path),
        target_pages=target_pages,
        toc_page_map=measured_headings,
        include_bookmarks=include_bookmarks,
    )

    # Assemble ground_truth.json
    records_gt: dict[str, Any] = {}
    for layout in RECORD_LAYOUTS:
        offset = 0
        fields_gt: list[dict[str, Any]] = []
        for field in layout.fields:
            resolved_codes = (
                list(APPENDIX_CODE_MAP[field.referenced_appendix])
                if field.referenced_appendix is not None
                else []
            )
            fields_gt.append(
                {
                    "field_code": field.field_code,
                    "field_name": field.field_name,
                    "start_offset": offset,
                    "length": field.length,
                    "data_type": field.data_type,
                    "mandatory": field.mandatory,
                    "description": field.description,
                    "referenced_appendix": field.referenced_appendix,
                    "resolved_code_values": resolved_codes,
                    "source_page": final_field_pages[field.field_code],
                    "section_id": layout.section_id,
                }
            )
            offset += field.length

        start_pg = min(f["source_page"] for f in fields_gt)
        end_pg = max(f["source_page"] for f in fields_gt)
        records_gt[layout.record_type] = {
            "record_type": layout.record_type,
            "record_version": layout.record_version,
            "section_id": layout.section_id,
            "start_page": start_pg,
            "end_page": end_pg,
            "total_length": offset,
            "field_count": len(fields_gt),
            "fields": fields_gt,
        }

    ground_truth = {
        "document_filename": filename,
        "total_pages": total_pages,
        "toc_pages": final_headings,
        "appendices": {
            app.appendix_name: {
                "section_id": app.section_id,
                "title": app.title,
                "page": final_headings[app.section_id],
                "codes": [r.code for r in app.rows],
            }
            for app in APPENDICES
        },
        "records": records_gt,
    }
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return pdf_path, gt_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic SEPA Core Banking Technical Specification PDF and ground_truth.json."
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=120,
        help="Approximate target page count (supports 30 to 700+ pages). Default: 120.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evals/fixtures"),
        help="Directory where PDF and ground_truth.json will be saved.",
    )
    parser.add_argument(
        "--no-bookmarks",
        action="store_true",
        help="Omit PDF outlines/bookmarks to test textual TOC fallback extraction.",
    )
    args = parser.parse_args()

    pdf_path, gt_path = generate_banking_manual(
        args.output_dir,
        target_pages=args.pages,
        include_bookmarks=not args.no_bookmarks,
    )
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    print(f"Generated PDF:          {pdf_path} ({gt['total_pages']} pages)")
    print(f"Generated ground truth: {gt_path}")
    for rec_type, rec in gt["records"].items():
        print(
            f"  - {rec_type} (v{rec['record_version']}): {rec['field_count']} fields, "
            f"{rec['total_length']} bytes, pages {rec['start_page']}-{rec['end_page']}"
        )


if __name__ == "__main__":
    main()
