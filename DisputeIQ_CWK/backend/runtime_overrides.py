"""Persisted, conservative runtime fixes used by the local DisputeIQ API.
These overrides preserve the original specialist agents and add explicit
intake validation and safe operational routing around the existing orchestrator.
"""
from __future__ import annotations
import re
import pandas as pd
import agents


def install_overrides():
    if getattr(agents, "_DISPUTEIQ_OVERRIDES_INSTALLED", False):
        return

    original_intake = agents.DisputeUnderstandingAgent.run
    def validated_intake(self, ticket, account_hint=""):
        result = original_intake(self, ticket, account_hint)
        text = str(ticket).lower()

        # Only trust account identifiers explicitly supplied by the customer/hint.
        m_ticket = re.search(r"\bACC\d+\b", str(ticket), re.I)
        m_hint = re.search(r"\bACC\d+\b", str(account_hint), re.I)
        result["account"] = (m_hint or m_ticket).group(0).upper() if (m_hint or m_ticket) else ""
        result["account_validation"] = "explicitly_provided" if result["account"] else "missing_not_inferred"

        # Deterministic category correction for the key demonstrator scenarios.
        if any(x in text for x in ["charged twice", "charged two times", "duplicate charge", "debited twice", "withdrawing twice"]):
            result["dispute_type"] = "Duplicate charge"
        elif any(x in text for x in ["did not dispense", "didn't dispense", "no cash", "cash was not dispensed", "debited but no cash"]):
            result["dispute_type"] = "Failed withdrawal"
        elif any(x in text for x in ["returned unpaid", "unpaid cheque", "bounced cheque", "returned cheque"]):
            result["dispute_type"] = "Cheque dispute"
        elif any(x in text for x in ["do not recognise", "don't recognise", "unrecognised", "unauthorised", "unauthorized", "not authorised", "not authorized"]):
            result["dispute_type"] = "Fraud / unrecognised"
        elif any(x in text for x in ["information about", "transaction details", "need information", "enquiry about", "inquiry about"]):
            result["dispute_type"] = "Transaction enquiry"

        # Extract explicit DD/MM/YYYY or ISO dates without locale ambiguity.
        dm = re.search(r"\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/(20\d{2})\b", str(ticket))
        iso = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", str(ticket))
        if dm:
            d, m, y = dm.groups()
            parsed = pd.to_datetime(f"{d}/{m}/{y}", format="%d/%m/%Y", errors="coerce")
            if not pd.isna(parsed): result["date"] = parsed.strftime("%Y-%m-%d")
        elif iso:
            result["date"] = iso.group(0)

        # Channel is never inferred when absent.
        channel_patterns = [
            (r"\batm\b", "ATM"),
            (r"\bonline\b|\binternet banking\b|\bmobile banking\b", "Online"),
            (r"\bbranch\b|\bin person\b", "Branch"),
            (r"\bcheque\b|\bcheck\b", "Cheque"),
            (r"\bpos\b|\bpoint of sale\b|\bcard terminal\b", "POS"),
        ]
        explicit = next((name for pattern, name in channel_patterns if re.search(pattern, text)), None)
        result["channel"] = explicit or "Unknown"
        result["channel_validation"] = "explicitly_provided" if explicit else "not_provided_not_inferred"
        return result

    agents.DisputeUnderstandingAgent.run = validated_intake

    original_orchestrator = agents.DisputeOrchestrator.run
    def safe_routing(self, ticket, account_hint=""):
        case = original_orchestrator(self, ticket, account_hint)
        intake, evidence = case.get("a1", {}), case.get("a2", {})
        dtype = str(intake.get("dispute_type", "")).lower()
        txn = evidence.get("txn", {})
        status = str(txn.get("status", ""))
        found = bool(evidence.get("found"))

        if dtype == "transaction enquiry" and found:
            case["suggested"] = "Provide transaction information"
            case["decision_rule"] = "matched_transaction_information_request"
            case["reasons"] = ["The customer requested information about a transaction.", "A matching bank record was located.", "Provide the recorded transaction details; do not treat an information request as a fraud or refund claim.", "A human officer remains responsible if the customer subsequently disputes the transaction."]
        elif status == "DEBITED_NOT_DISPENSED":
            case["suggested"] = "Escalate to ATM operations"
            case["decision_rule"] = "atm_debit_without_cash_dispensed"
            case["reasons"] = ["The bank record is marked DEBITED_NOT_DISPENSED.", "Refer the debit and cash-dispensing records to ATM operations.", "This status alone does not establish fraud or refund eligibility.", "An authorised officer must review the evidence."]
        elif status == "RETURNED_UNPAID":
            case["suggested"] = "Escalate to cheque operations"
            case["decision_rule"] = "returned_unpaid_cheque"
            case["reasons"] = ["The bank record is marked RETURNED_UNPAID.", "Refer the return reason and associated records to cheque/payment operations.", "This status alone does not establish customer fault or refund eligibility.", "An authorised officer must review the evidence."]
        elif dtype == "duplicate charge" and found and evidence.get("duplicates"):
            case["suggested"] = "Escalate for manual review"
            case["decision_rule"] = "potential_duplicate_requires_verification"
            case["reasons"] = ["Potential duplicate transaction records were identified.", "Both records must be checked to establish whether the customer was charged twice.", "A matching pair does not independently establish refund eligibility.", "An authorised officer must verify the evidence."]
        elif dtype == "fraud / unrecognised" and found:
            case["suggested"] = "Escalate to fraud team"
            case["decision_rule"] = "unauthorised_transaction_requires_investigation"
            case["reasons"] = ["The customer reports that they do not recognise or authorise the transaction.", "A matching bank record does not establish customer authorisation.", "A synthetic model score cannot independently disprove the complaint.", "Refer the transaction for specialist investigation and retain human decision authority."]
        elif not found:
            case["suggested"] = "Request more information"
            case["decision_rule"] = "insufficient_transaction_evidence"
            case["reasons"] = ["No sufficiently close transaction record was identified.", "Request missing account or transaction details.", "An unsuccessful match is not proof that the complaint is invalid.", "Do not reach a final conclusion until sufficient evidence is available."]

        case["human_approval_required"] = True
        case["system"] = case.get("system", {})
        case["system"]["human_approval_required"] = True
        case["system"]["automated_actions_performed"] = []
        case["a7"] = self.narrative.run(case)
        return case

    agents.DisputeOrchestrator.run = safe_routing
    agents._DISPUTEIQ_OVERRIDES_INSTALLED = True
