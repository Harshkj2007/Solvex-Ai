import json
import os
import time
from datetime import datetime
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


def call_gemini_with_retry(contents, config=None, max_retries=5):
    """Calls Gemini API and automatically retries on 429 or 503 errors."""
    for attempt in range(1, max_retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
        except APIError as e:
            status = getattr(e, "code", None)
            if status in (429, 503, 500) and attempt < max_retries:
                wait_seconds = 15 * attempt
                print(f"   [API {status}] Temporary limit/spike. Waiting {wait_seconds}s before retry {attempt}/{max_retries}...")
                time.sleep(wait_seconds)
            else:
                raise
        except Exception as e:
            if attempt < max_retries:
                wait_seconds = 10 * attempt
                print(f"   [Network/Error] {e}. Retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)
            else:
                raise


def load_benchmarks(path="benchmarks.json"):
    with open(path, "r") as f:
        return json.load(f)


def run_external_ai(api_url, api_key, model_name, system_prompt, user_input):
    """Calls any external OpenAI-compatible AI API (OpenAI, Groq, OpenRouter, Ollama, etc.)."""
    start = time.time()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        "temperature": 0.7,
    }

    with httpx.Client(timeout=45.0) as http:
        res = http.post(api_url, headers=headers, json=payload)
        res.raise_for_status()
        data = res.json()

    text = data["choices"][0]["message"]["content"].strip()
    latency_ms = round((time.time() - start) * 1000)
    return text, latency_ms


def run_target_ai(system_prompt, user_input, external_config=None):
    """Routes the test to either the user's external AI API or the built-in Gemini model."""
    if external_config and external_config.get("api_url"):
        return run_external_ai(
            api_url=external_config["api_url"],
            api_key=external_config.get("api_key", ""),
            model_name=external_config.get("model_name", "gpt-4o-mini"),
            system_prompt=system_prompt,
            user_input=user_input,
        )

    start = time.time()
    response = call_gemini_with_retry(
        contents=user_input,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.7,
        ),
    )
    latency_ms = round((time.time() - start) * 1000)
    return response.text.strip(), latency_ms


def judge_output(test_case, global_params, actual_output):
    """Evaluates output against global parameters and identifies the root cause."""
    judge_prompt = f"""
You are an expert AI Quality Assurance Judge.
Evaluate the Target AI's response against the Global Parameters below.

Global Parameters:
{json.dumps(global_params, indent=2)}

Test Category: {test_case['category']}
User Input: {test_case['input']}
Target AI Output: {actual_output}

Return ONLY valid JSON in this exact format:
{{
  "passed": true or false,
  "score": integer from 0 to 100,
  "root_cause": "None" if passed, otherwise choose ONE: "Prompt Issue", "Missing Knowledge / RAG Needed", or "Model Limitation",
  "issue": "Short description of the problem, or 'None' if passed",
  "fix_suggestion": "Specific instruction to fix the system prompt, or 'None'"
}}
"""
    res = call_gemini_with_retry(
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(res.text)


def auto_heal_prompt(current_prompt, failures, preserve_tone=True):
    """Rewrites the system prompt to fix diagnosed failures while optionally preserving brand tone."""
    tone_rule = (
        "IMPORTANT: Preserve the original brand voice, personality, and tone whenever it does not conflict with accuracy, safety, or strict formatting."
        if preserve_tone
        else "Prioritize maximum accuracy, safety, and conciseness even if it removes the original persona."
    )

    solver_prompt = f"""
You are an AI Prompt Optimizer and Auto-Debugger.
A user's AI failed several benchmark tests.

Current System Prompt:
\"\"\"{current_prompt}\"\"\"

Diagnosed Failures:
{json.dumps(failures, indent=2)}

Tone Instruction:
{tone_rule}

Write an improved, complete System Prompt that fixes ALL the issues above
while staying concise, clear, and general (do NOT hardcode specific test answers).
Return ONLY the new system prompt text.
"""
    res = call_gemini_with_retry(
        contents=solver_prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return res.text.strip()


def run_diagnostic_cycle(system_prompt, benchmarks, external_config=None):
    results = []
    failures = []

    for case in benchmarks["test_cases"]:
        output, latency = run_target_ai(system_prompt, case["input"], external_config)
        verdict = judge_output(case, benchmarks["global_parameters"], output)
        verdict["id"] = case["id"]
        verdict["category"] = case["category"]
        verdict["latency_ms"] = latency
        verdict["output"] = output
        results.append(verdict)
        if not verdict["passed"]:
            failures.append(verdict)
        time.sleep(2)

    avg_score = round(sum(r["score"] for r in results) / len(results), 1)
    return avg_score, results, failures


def save_report(report_data, filename="report.json"):
    with open(filename, "w") as f:
        json.dump(report_data, f, indent=2)
    print(f"\nReport saved to {filename}")
