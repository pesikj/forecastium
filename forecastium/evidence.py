"""Combine parallel reports without modifying worker outputs or prior forecasts."""

from urllib.parse import urldefrag

from .models import Evidence, ForecastState


def merge_evidence(state: ForecastState) -> dict:
    evidence = state.evidence.copy()
    limitations = state.limitations.copy()
    sources = {urldefrag(str(f.url)).url: f.source_id for f in evidence.values()}
    seen = {(f.source_id, f.excerpt) for f in evidence.values()}
    followup = "followup" in state.reports
    names = ["followup"] if followup else sorted(state.reports)

    for name in names:
        report = state.reports[name]
        limitations[name] = report.limitations
        for index, finding in enumerate(report.findings, 1):
            url = urldefrag(str(finding.url)).url
            source_id = sources.setdefault(url, f"source{len(sources) + 1}")
            key = source_id, finding.excerpt
            if key in seen:
                continue
            seen.add(key)
            evidence[f"{name}.{index}"] = Evidence(
                **finding.model_dump(), source_id=source_id, retrieved=report.retrieved
            )

    if not followup:
        return {"evidence": evidence, "limitations": limitations}
    if len(evidence) == len(state.evidence):
        report = state.reports["followup"]
        return {"reason": report.limitations if report.failed else "No new evidence from follow-up"}
    return {
        "evidence": evidence,
        "limitations": limitations,
        "new_evidence": True,
        "reason": "Follow-up evidence reviewed",
    }


def evidence_context(state: ForecastState) -> dict:
    return state.model_dump(mode="json", include={"evidence", "limitations"})
