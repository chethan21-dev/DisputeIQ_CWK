"""DisputeIQ multi-agent decision-support system.

Agents are independent specialists that produce typed evidence artefacts. The
orchestrator coordinates them; no agent can execute a refund or block an account.
"""
from __future__ import annotations
import json, os, re, statistics, math
from datetime import datetime, timedelta
from typing import Any
import numpy as np
import pandas as pd

OUTCOMES = ["Approve refund", "Reject dispute", "Escalate to fraud team", "Refer for AML review", "Request more information", "Escalate for manual review"]
DB = pd.DataFrame()
ML_MODEL = None
ML_FEATURES = []
ANOMALY_MODEL = None
LLM_PIPELINE = None


def load_data(path: str):
    global DB
    df = pd.read_csv(path)
    required = {"txn_id","timestamp","account","type","amount","old_balance","new_balance","counterparty","channel","status"}
    missing = required - set(df.columns)
    if missing: raise ValueError(f"Transaction CSV missing required columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for c in ["amount","old_balance","new_balance"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    for c in ["txn_id","account","type","counterparty","channel","status"]: df[c] = df[c].fillna("").astype(str)
    DB = df.sort_values("timestamp").reset_index(drop=True)
    return DB


def register_models(ml_model=None, feature_names=None, anomaly_model=None, llm_pipeline=None):
    global ML_MODEL, ML_FEATURES, ANOMALY_MODEL, LLM_PIPELINE
    ML_MODEL, ML_FEATURES, ANOMALY_MODEL, LLM_PIPELINE = ml_model, feature_names or [], anomaly_model, llm_pipeline


def _safe_json_from_text(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.I|re.M).strip()
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else {}


def _rule_extract(ticket: str, account_hint=""):
    t = ticket.lower()
    categories = {
      "Fraud / unrecognised": ["fraud","unrecognised","unrecognized","did not authorise","didn't authorise","stolen","hacked","scam"],
      "Duplicate charge": ["twice","duplicate","double charged","charged again"],
      "Failed withdrawal": ["atm","cash not dispensed","did not dispense","no cash","didn't give"],
      "Cheque dispute": ["cheque","check","bounced","returned unpaid"],
      "Fee dispute": ["fee","charge","overdraft"],
    }
    scores={k:sum(w in t for w in words) for k,words in categories.items()}
    category=max(scores,key=scores.get) if max(scores.values(),default=0)>0 else "Unclassified dispute"
    m=re.search(r"[£$]\s?([\d,]+(?:\.\d{1,2})?)|([\d,]+(?:\.\d{1,2})?)\s?(?:gbp|pounds)",ticket,re.I)
    amount=float((m.group(1) or m.group(2)).replace(",","")) if m else None
    d=re.search(r"\b(20\d{2}-\d{2}-\d{2})\b",ticket)
    date=d.group(1) if d else None
    acc=re.search(r"\bACC\d{4,}\b",ticket,re.I)
    account=(acc.group(0) if acc else account_hint).strip().upper()
    channel=next((x for x in ["ATM","Cheque","Branch","Online"] if x.lower() in t),"Unknown")
    urgency="High" if any(x in t for x in ["urgent","immediately","hacked","stolen","fraud"]) else ("Medium" if (amount or 0)>1000 else "Low")
    return {"dispute_type":category,"amount":amount,"date":date,"account":account,"channel":channel,"urgency":urgency,"confidence":0.55 if category!="Unclassified dispute" else 0.25,"extraction_method":"rules_fallback"}


class DisputeUnderstandingAgent:
    """LLM-assisted complaint interpretation, with deterministic fallback."""
    name="Dispute Understanding Agent"
    def run(self, ticket, account_hint=""):
        fallback=_rule_extract(ticket,account_hint)
        if LLM_PIPELINE is None:
            fallback["llm_status"]="not_loaded_using_fallback"
            return fallback
        prompt=("You are a banking dispute intake parser. Extract facts only; never infer guilt or a decision. "
          "Return one JSON object with keys dispute_type, amount (number or null), date (YYYY-MM-DD or null), "
          "account, channel, urgency (Low/Medium/High), missing_information (array), confidence (0 to 1). "
          "Allowed dispute_type values: Fraud / unrecognised, Duplicate charge, Failed withdrawal, Cheque dispute, Fee dispute, Unclassified dispute. "
          "If a fact is absent use null or an empty string. Do not add prose.\nComplaint: "+ticket+"\nAccount hint: "+str(account_hint))
        try:
            out=LLM_PIPELINE(prompt,max_new_tokens=180,do_sample=False,return_full_text=False)[0]["generated_text"]
            parsed=_safe_json_from_text(out)
            result={**fallback,**{k:parsed[k] for k in ["dispute_type","amount","date","account","channel","urgency","confidence","missing_information"] if k in parsed}}
            if result.get("amount") is not None: result["amount"]=float(result["amount"])
            result["account"]=(result.get("account") or account_hint or "").upper()
            result["extraction_method"]="qwen_llm"
            result["llm_status"]="loaded"
            return result
        except Exception as exc:
            fallback["llm_status"]=f"fallback_after_llm_error: {type(exc).__name__}"
            return fallback


class TransactionEvidenceAgent:
    """Independent retrieval agent: searches bank records and returns ranked evidence."""
    name="Transaction Evidence Agent"
    def run(self, intake):
        if DB.empty: return {"found":False,"candidates":[],"flags":[["warn","Transaction dataset is not loaded"]],"history":[]}
        rows=DB[DB.account.str.upper()==str(intake.get("account","")).upper()].copy() if intake.get("account") else DB.iloc[0:0].copy()
        if rows.empty: return {"found":False,"candidates":[],"flags":[["warn","No account match. Request account details before reaching a conclusion."]],"history":[]}
        rows["amount_gap"]=(rows.amount-float(intake["amount"])).abs() if intake.get("amount") is not None else 0.0
        if intake.get("date"):
            target=pd.to_datetime(intake["date"],errors="coerce")
            rows["date_gap"]=(rows.timestamp.dt.normalize()-target.normalize()).abs().dt.days if not pd.isna(target) else 0
        else: rows["date_gap"]=0
        rows["rank_score"]=rows.amount_gap.fillna(0)*0.01+rows.date_gap.fillna(0)*10
        candidates=rows.sort_values("rank_score").head(8)
        if intake.get("amount") is not None: candidates=candidates[candidates.amount_gap<=max(2.0,0.01*float(intake["amount"]))]
        if intake.get("date") and not pd.isna(pd.to_datetime(intake["date"],errors="coerce")): candidates=candidates[candidates.date_gap<=3]
        if candidates.empty:
            return {"found":False,"candidates":[],"flags":[["warn","No close transaction match. This is insufficient evidence, not proof that the dispute is invalid."]],"history":rows.tail(8).drop(columns=["amount_gap","date_gap","rank_score"]).fillna("").to_dict("records")}
        chosen=candidates.iloc[0]
        dups=rows[(rows.txn_id!=chosen.txn_id)&(rows.type==chosen.type)&((rows.amount-chosen.amount).abs()<0.01)&(rows.counterparty==chosen.counterparty)&((rows.timestamp-chosen.timestamp).abs()<=pd.Timedelta(minutes=10))]
        flags=[]
        if len(dups): flags.append(["risk",f"Potential duplicate transaction(s): {', '.join(dups.txn_id.tolist())}"])
        expected=chosen.old_balance if chosen.status=="RETURNED_UNPAID" else (chosen.old_balance-chosen.amount if chosen.type in {"CASH_OUT","TRANSFER","PAYMENT","CHEQUE","FEE"} else chosen.old_balance+chosen.amount)
        if abs(expected-chosen.new_balance)>0.02: flags.append(["risk","Recorded balance movement is inconsistent with the transaction amount"])
        if chosen.status not in {"OK","RETURNED_UNPAID"}: flags.append(["risk",f"Bank record status: {chosen.status}"])
        if chosen.timestamp.hour<6: flags.append(["warn","Transaction occurred between midnight and 06:00"])
        if not flags: flags.append(["ok","Candidate transaction matched; no duplicate or balance inconsistency found"])
        history=rows[(rows.timestamp>=chosen.timestamp-pd.Timedelta(days=3))&(rows.timestamp<=chosen.timestamp+pd.Timedelta(days=3))].tail(12)
        def serial(s):
            x=s.drop(labels=["amount_gap","date_gap","rank_score"],errors="ignore").to_dict(); x["timestamp"]=str(x["timestamp"]); return {k:(v if pd.notna(v) else "") for k,v in x.items()}
        return {"found":True,"txn":serial(chosen),"candidates":[serial(r) for _,r in candidates.iterrows()],"duplicates":dups.txn_id.tolist(),"flags":flags,"history":[serial(r) for _,r in history.iterrows()],"match_quality":"high" if float(chosen.rank_score)<1 else "review"}


class PolicyReasoningAgent:
    """Rule/policy agent evaluates transaction state without making final customer decisions."""
    name="Policy Reasoning Agent"
    def run(self, evidence):
        if not evidence.get("found"): return {"level":"unknown","checks":[],"headline":"Policy assessment deferred: transaction not verified"}
        t=evidence["txn"]; checks=[]
        if t["type"]=="CHEQUE" and t["status"]=="RETURNED_UNPAID": checks.append({"rule":"returned_cheque","result":"triggered","detail":"Bank record marks cheque as returned unpaid."})
        if t["type"]=="FEE" and t["old_balance"]<50: checks.append({"rule":"low_balance_fee_demo_rule","result":"triggered","detail":"Simulated demonstration policy: fee posted when opening balance was below £50. This is not a real bank policy."})
        if t["type"]=="CASH_OUT" and t["status"]=="DEBITED_NOT_DISPENSED": checks.append({"rule":"atm_non_dispense","result":"triggered","detail":"Transaction status indicates debit without cash dispense."})
        if not checks: checks.append({"rule":"standard_balance_check","result":"passed","detail":"No special policy exception was identified from the available fields."})
        risk=any(x["result"]=="triggered" and x["rule"]!="low_balance_fee_demo_rule" for x in checks)
        return {"level":"risk" if risk else "warn" if any(x["result"]=="triggered" for x in checks) else "ok","checks":checks,"headline":"Policy exception identified" if risk else "Policy checks completed; officer review required"}


_NUMERIC_FEATURES=["log_amount","amount_to_median","hour","is_night","new_counterparty","balance_drain_ratio","is_online","is_transfer","recent_txn_count","status_exception","is_weekend"]

def _feature_row(txn, history=None):
    history=history or []
    prev=[r for r in history if r.get("timestamp","")<txn.get("timestamp","") and r.get("type") in {"CASH_OUT","TRANSFER","PAYMENT","CHEQUE","FEE"}]
    med=float(np.median([float(r.get("amount",0)) for r in prev])) if prev else max(float(txn.get("amount",0)),1.0)
    try: dt=pd.to_datetime(txn.get("timestamp"))
    except: dt=pd.Timestamp("2026-01-01")
    known={r.get("counterparty") for r in prev}
    amount=float(txn.get("amount",0)); old=float(txn.get("old_balance",0))
    return {"log_amount":math.log1p(max(0,amount)),"amount_to_median":amount/max(med,1),"hour":dt.hour,"is_night":int(dt.hour<6),"new_counterparty":int(bool(txn.get("counterparty")) and txn.get("counterparty") not in known),"balance_drain_ratio":amount/max(old,1),"is_online":int(txn.get("channel")=="Online"),"is_transfer":int(txn.get("type")=="TRANSFER"),"recent_txn_count":len([r for r in history if abs((pd.to_datetime(r.get("timestamp"))-dt).total_seconds())<=86400]),"status_exception":int(txn.get("status") not in {"OK","RETURNED_UNPAID"}),"is_weekend":int(dt.dayofweek>=5)}


class FraudPredictionAgent:
    """Trained RandomForest classifier; labels are synthetic weak-supervision proxies."""
    name="Fraud ML Agent"
    def run(self,evidence):
        if not evidence.get("found"): return {"available":False,"score":None,"level":"unknown","factors":[],"model":"RandomForest (not loaded)"}
        feats=_feature_row(evidence["txn"],evidence.get("history",[])); score=None; label=None
        if ML_MODEL is not None:
            X=pd.DataFrame([[feats.get(k,0) for k in ML_FEATURES]],columns=ML_FEATURES)
            try: score=float(ML_MODEL.predict_proba(X)[0][1]); label=int(ML_MODEL.predict(X)[0])
            except Exception: score=None
        if score is None:
            # Transparent non-ML fallback; never mislabelled as a trained prediction.
            score=min(.99,.08+.24*feats["is_night"]+.22*feats["new_counterparty"]+.2*(feats["amount_to_median"]>=5)+.2*(feats["balance_drain_ratio"]>=.9)+.15*feats["status_exception"])
            model="heuristic_fallback"
        else: model="RandomForest trained on synthetic weak labels"
        level="risk" if score>=.65 else "warn" if score>=.35 else "ok"
        factors=[]
        for k,desc in [("is_night","Night-time transaction"),("new_counterparty","New counterparty"),("status_exception","Exceptional transaction status")]:
            if feats[k]: factors.append(desc)
        if feats["amount_to_median"]>=5: factors.append("Amount is at least 5× prior median debit")
        if feats["balance_drain_ratio"]>=.9: factors.append("Transaction uses at least 90% of prior balance")
        return {"available":ML_MODEL is not None,"score":round(score,4),"predicted_proxy_class":label,"level":level,"factors":factors,"features":feats,"model":model,"label_caveat":"Scores estimate synthetic proxy-risk patterns, not real-world fraud probability."}


class AMLPatternAgent:
    """Independent transaction-pattern monitor; IsolationForest score plus interpretable patterns."""
    name="AML Pattern Agent"
    def run(self,evidence):
        if not evidence.get("found"): return {"score":0,"level":"unknown","signals":[],"headline":"AML analysis deferred"}
        t=evidence["txn"]; hist=evidence.get("history",[]); amount=float(t["amount"]); signals=[]; score=0
        transfers=[r for r in hist if r.get("type")=="TRANSFER"]
        band=[r for r in transfers if 8000<=float(r.get("amount",0))<10000]
        recipients={r.get("counterparty") for r in transfers if float(r.get("amount",0))>=5000}
        if len(band)>=3: signals.append(f"Repeated near-threshold transfers observed ({len(band)} in retrieved history)"); score+=.45
        if len(recipients)>=4: signals.append(f"Large-transfer fan-out to {len(recipients)} counterparties"); score+=.3
        credits=[r for r in hist if r.get("type") in {"DEPOSIT","CASH_IN"} and float(r.get("amount",0))>=5000]
        if any(0<=(pd.to_datetime(t["timestamp"])-pd.to_datetime(r["timestamp"])).total_seconds()<=172800 and amount>=.9*float(r["amount"]) for r in credits): signals.append("Large credit followed by a comparable debit within 48 hours"); score+=.35
        anomaly=None
        if ANOMALY_MODEL is not None:
            try:
                feats=_feature_row(t,hist); X=pd.DataFrame([[feats[k] for k in _NUMERIC_FEATURES]],columns=_NUMERIC_FEATURES)
                anomaly=float(-ANOMALY_MODEL.decision_function(X)[0]); score=max(score,min(.5,max(0,anomaly)))
            except Exception: pass
        score=min(1.0,score); level="risk" if score>=.65 else "warn" if score>=.3 else "ok"
        return {"score":round(score,3),"level":level,"signals":signals or ["No configured pattern threshold was triggered"],"anomaly_score":anomaly,"headline":"Refer for specialist AML review" if level=="risk" else "No high-confidence AML pattern identified","caveat":"Pattern flags are triage signals, not evidence of a crime or a regulatory finding."}


class ExplainabilityAgent:
    """Dedicated XAI agent: turns model features and observed records into traceable explanations."""
    name="Explainability (XAI) Agent"
    def run(self,fraud,evidence,policy,aml):
        reasons=[]
        if fraud.get("score") is not None: reasons.append({"source":"fraud_model","finding":f"Proxy risk score {fraud['score']:.3f}; model={fraud.get('model')}"})
        for f in fraud.get("factors",[]): reasons.append({"source":"fraud_features","finding":f})
        for flag in evidence.get("flags",[]): reasons.append({"source":"transaction_evidence","finding":flag[1]})
        for check in policy.get("checks",[]):
            if check["result"]=="triggered": reasons.append({"source":"policy_rule","finding":check["detail"]})
        for signal in aml.get("signals",[]):
            if "No configured" not in signal: reasons.append({"source":"aml_pattern","finding":signal})
        global_importance=[]
        if ML_MODEL is not None and hasattr(ML_MODEL,"feature_importances_"):
            global_importance=sorted([{"feature":k,"importance":float(v)} for k,v in zip(ML_FEATURES,ML_MODEL.feature_importances_)],key=lambda x:-x["importance"])[:6]
        return {"agent":self.name,"local_evidence":reasons,"global_feature_importance":global_importance,"limitations":["Model training labels are weak synthetic proxies, not adjudicated fraud outcomes.","Feature importance is associational and does not establish causality.","A missing transaction match is not proof that the customer is wrong."],"confidence_note":"Treat all automated scores as triage evidence; a trained officer must decide."}


class LLMCaseNarrativeAgent:
    """LLM creates a constrained plain-language summary from already-computed evidence."""
    name="LLM Case Synthesis Agent"
    def run(self,case):
        facts={"dispute":case["a1"],"transaction_found":case["a2"].get("found"),"transaction_flags":case["a2"].get("flags"),"fraud":case["a4"],"aml":case["a5"],"policy":case["a3"],"recommendation":case["suggested"],"xai":case["a6"]}
        if LLM_PIPELINE is None:
            return {"summary":f"The system recommends {case['suggested']}. This is a decision-support output based on the retrieved transaction evidence, policy checks and risk indicators. A human officer must review the evidence and make the final decision.","method":"template_fallback"}
        prompt="Write a concise case summary in 3-4 sentences using ONLY the JSON facts below. Do not add facts, claim criminality, promise a refund, or change the recommendation. Explicitly say a human officer decides.\nFACTS="+json.dumps(facts,default=str)[:5000]
        try:
            text=LLM_PIPELINE(prompt,max_new_tokens=150,do_sample=False,return_full_text=False)[0]["generated_text"].strip()
            return {"summary":text,"method":"qwen_llm_grounded_in_case_json"}
        except Exception as e:
            return {"summary":f"The system recommends {case['suggested']}. Human review is required; automated risk scores are triage signals only.","method":f"fallback:{type(e).__name__}"}


class DisputeOrchestrator:
    def __init__(self):
        self.intake=DisputeUnderstandingAgent(); self.evidence=TransactionEvidenceAgent(); self.policy=PolicyReasoningAgent(); self.fraud=FraudPredictionAgent(); self.aml=AMLPatternAgent(); self.xai=ExplainabilityAgent(); self.narrative=LLMCaseNarrativeAgent()
    def run(self,ticket,account_hint=""):
        a1=self.intake.run(ticket,account_hint)
        # Independent specialists receive the shared case context and return separate findings.
        a2=self.evidence.run(a1); a3=self.policy.run(a2); a4=self.fraud.run(a2); a5=self.aml.run(a2)
        if not a2.get("found"):
            suggested="Request more information"; reasons=["The available records do not establish a reliable transaction match.","Request the account identifier, amount and approximate transaction date."]
        elif a5["level"]=="risk": suggested="Refer for AML review"; reasons=a5["signals"]
        elif a4["level"]=="risk": suggested="Escalate to fraud team"; reasons=a4["factors"] or ["ML risk score exceeded the configured triage threshold"]
        elif a3["level"]=="risk": suggested="Escalate to fraud team"; reasons=[a3["headline"]]
        elif a2.get("duplicates"):
            suggested="Escalate for manual review"
            duplicate_ids = ", ".join(a2["duplicates"])
            matched_id = a2.get("txn", {}).get("txn_id", "unknown")
            reasons=["Potential duplicate transaction identified; this is not sufficient by itself to establish refund eligibility.", f"Related transaction(s): {duplicate_ids}.", f"Matched transaction: {matched_id}.", "An officer must verify both debits and confirm whether a refund is appropriate."]
        elif a3["level"]=="warn": suggested="Request more information"; reasons=[x["detail"] for x in a3["checks"]]
        elif a4["level"]=="warn": suggested="Escalate to fraud team"; reasons=["Medium proxy-risk score; review the model factors."]
        else: suggested="Reject dispute"; reasons=["No material discrepancy was found in the available records; this is not an automatic final decision."]
        case={"a1":a1,"a2":a2,"a3":a3,"a4":a4,"a5":a5,"suggested":suggested,"reasons":reasons}
        case["a6"]=self.xai.run(a4,a2,a3,a5)
        case["a7"]=self.narrative.run(case)
        case["system"]={"agents_run":[self.intake.name,self.evidence.name,self.policy.name,self.fraud.name,self.aml.name,self.xai.name,self.narrative.name],"human_approval_required":True,"automated_actions_performed":[],"model_status":{"ml_loaded":ML_MODEL is not None,"llm_loaded":LLM_PIPELINE is not None,"anomaly_loaded":ANOMALY_MODEL is not None}}
        return case

_ORCHESTRATOR=DisputeOrchestrator()
def run_pipeline(text,account_hint=""):
    if len((text or "").strip())<10: raise ValueError("Please provide a complaint of at least 10 characters.")
    return _ORCHESTRATOR.run(text,account_hint)
