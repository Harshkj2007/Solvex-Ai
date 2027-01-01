from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from debugger import (
    MODEL,
    auto_heal_prompt,
    load_benchmarks,
    run_diagnostic_cycle,
    save_report,
)

app = FastAPI()


class DiagnoseRequest(BaseModel):
    prompt: str
    max_tests: int = 4
    preserve_tone: bool = True
    custom_tests: List[str] = []
    provider: str = "gemini"  # "gemini" or "external"
    api_url: Optional[str] = ""
    api_key: Optional[str] = ""
    model_name: Optional[str] = ""


@app.get("/")
def serve_dashboard():
    return FileResponse("index.html")


@app.post("/api/diagnose")
def run_web_diagnostic(req: DiagnoseRequest):
    benchmarks = load_benchmarks()
    selected_cases = list(benchmarks["test_cases"][: req.max_tests])

    # Add any custom business test cases entered by the user
    for idx, text in enumerate(req.custom_tests, start=1):
        clean = text.strip()
        if clean:
            selected_cases.append({
                "id": f"custom_{idx:02d}",
                "category": "custom_business",
                "input": clean,
            })

    subset = {
        "global_parameters": benchmarks["global_parameters"],
        "test_cases": selected_cases,
    }

    external_config = None
    target_label = MODEL
    if req.provider == "external":
        if not req.api_url or not req.model_name:
            raise HTTPException(status_code=400, detail="External API URL and Model Name are required.")
        external_config = {
            "api_url": req.api_url.strip(),
            "api_key": (req.api_key or "").strip(),
            "model_name": req.model_name.strip(),
        }
        target_label = req.model_name.strip()

    try:
        r1_score, r1_results, r1_failures = run_diagnostic_cycle(req.prompt, subset, external_config)

        if r1_failures:
            healed_prompt = auto_heal_prompt(req.prompt, r1_failures, preserve_tone=req.preserve_tone)
            r2_score, r2_results, r2_failures = run_diagnostic_cycle(healed_prompt, subset, external_config)
        else:
            healed_prompt = req.prompt
            r2_score, r2_results, r2_failures = r1_score, r1_results, r1_failures
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Target AI Error: {str(e)}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "target_model": target_label,
        "initial_prompt": req.prompt,
        "final_prompt": healed_prompt,
        "round1": {"score": r1_score, "results": r1_results},
        "round2": {"score": r2_score, "results": r2_results},
    }
    save_report(report)
    return report
