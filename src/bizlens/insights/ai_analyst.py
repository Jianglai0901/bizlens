"""Interactive AI Data Analyst: Generates & safely executes Pandas/Plotly code on the live DataFrame."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from bizlens.core.i18n import tr
from bizlens.skills.manager import AnalysisSkill


FORBIDDEN_CODE_PATTERNS = [
    r"\bimport\s+(os|sys|subprocess|shutil|pathlib|socket|requests|urllib|http)\b",
    r"\bfrom\s+(os|sys|subprocess|shutil|pathlib|socket|requests|urllib)\b",
    r"\b(__import__|eval|exec|open|compile|globals|locals)\s*\(",
]


@dataclass
class AIAnalysisTurn:
    """Result of a single interactive AI data analysis question."""

    question: str
    answer: str
    code: str = ""
    result_df: Optional[pd.DataFrame] = None
    result_fig: Optional[Any] = None
    error: Optional[str] = None


def _build_dataframe_context(df: pd.DataFrame) -> str:
    col_lines: list[str] = []
    for col in df.columns[:40]:
        s = df[col]
        miss_pct = s.isna().mean() * 100.0
        nunique = s.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            stat_s = f"min={clean.min():.2f}, median={clean.median():.2f}, max={clean.max():.2f}" if not clean.empty else "all NaN"
        else:
            vals = s.dropna().astype(str).value_counts().head(5).index.tolist()
            stat_s = f"top_values={vals}"
        col_lines.append(f"- `{col}` ({s.dtype}, missing={miss_pct:.1f}%, unique={nunique}): {stat_s}")

    sample_md = df.head(4).to_dict(orient="records")
    return (
        f"DataFrame `df` shape: {len(df)} rows × {df.shape[1]} columns.\n"
        f"Columns:\n" + "\n".join(col_lines) + "\n\n"
        f"Sample rows:\n{json.dumps(sample_md, ensure_ascii=False, default=str)}"
    )


def _check_code_safety(code: str) -> Optional[str]:
    for pat in FORBIDDEN_CODE_PATTERNS:
        if re.search(pat, code):
            return f"Blocked unsafe operation matching `{pat}`"
    return None


def _execute_analysis_code(df: pd.DataFrame, code: str) -> tuple[Optional[pd.DataFrame], Optional[Any], str, Optional[str]]:
    """Run AI-generated Pandas/Plotly analysis code in a restricted sandbox namespace."""
    unsafe_msg = _check_code_safety(code)
    if unsafe_msg:
        return None, None, "", unsafe_msg

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "px": px,
        "go": go,
        "stats": stats,
        "result_df": None,
        "result_fig": None,
        "result_text": "",
    }
    try:
        exec(code, ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return None, None, "", f"{type(exc).__name__}: {exc}"

    out_df = ns.get("result_df") if isinstance(ns.get("result_df"), pd.DataFrame) else None
    out_fig = ns.get("result_fig")
    if out_fig is not None and not hasattr(out_fig, "to_plotly_json"):
        out_fig = None
    out_txt = str(ns.get("result_text") or "")
    return out_df, out_fig, out_txt, None


def ask_ai_data_analyst(
    df: pd.DataFrame,
    question: str,
    api_key: str,
    base_url: str = "https://api.deepseek.com/v1",
    model: str = "deepseek-chat",
    skill: Optional[AnalysisSkill] = None,
    lang: str = "zh",
) -> AIAnalysisTurn:
    """Use LLM + active Skill to write & execute real Pandas/Plotly code on df and interpret the computed output."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key.strip(), base_url=base_url.strip() or None)
    df_context = _build_dataframe_context(df)

    skill_ctx = ""
    if skill is not None:
        skill_ctx = (
            f"\nACTIVE DOMAIN SKILL: {skill.name} ({skill.domain})\n"
            f"Skill SOP:\n{skill.instructions[:1600]}\n"
        )

    lang_rule = (
        "Write all chart titles, axis labels, and explanations in crisp English."
        if lang == "en"
        else "图表标题、坐标轴及文字结论请全部使用专业清晰的简体中文。"
    )

    system_prompt = (
        "You are an expert Python Data Analyst working inside BizLens. "
        "Given a pandas DataFrame `df` and a user's analytical question, generate clean Python code to compute the exact answer and (when helpful) build an interactive Plotly chart.\n"
        "Pre-imported variables in execution scope: `df` (pandas DataFrame), `pd`, `np`, `px` (plotly.express), `go` (plotly.graph_objects), `stats` (scipy.stats).\n"
        "Rules for your Python code:\n"
        "1. Do NOT use import statements, file I/O, or network calls — everything needed (`df`, `pd`, `np`, `px`, `go`, `stats`) is already provided.\n"
        "2. Assign your summary table (if any) to `result_df` (a pandas DataFrame).\n"
        "3. Assign your Plotly chart (if helpful) to `result_fig` (a plotly Figure with template='plotly_white').\n"
        "4. Assign a concise factual string of computed numbers to `result_text`.\n"
        "5. Handle NaNs gracefully (dropna / fillna) and avoid Pandas 3 chained assignment.\n"
        f"6. {lang_rule}\n"
        "Return ONLY a valid JSON object with keys: `python_code` (string) and `plan` (short string)."
        + skill_ctx
    )

    resp = client.chat.completions.create(
        model=model.strip(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{df_context}\n\nUser Question:\n{question}"},
        ],
        temperature=0.1,
    )
    raw = (resp.choices[0].message.content or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL)
    json_str = fence.group(1) if fence else raw
    parsed = json.loads(json_str)
    code = str(parsed.get("python_code") or "").strip()

    out_df, out_fig, out_txt, exec_err = _execute_analysis_code(df, code)

    # One automatic self-repair attempt if execution failed
    if exec_err is not None and code:
        fix_resp = client.chat.completions.create(
            model=model.strip(),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{df_context}\n\nUser Question: {question}"},
                {"role": "assistant", "content": json.dumps({"python_code": code, "plan": ""}, ensure_ascii=False)},
                {
                    "role": "user",
                    "content": f"The code failed with error: {exec_err}. Fix the bug and return ONLY the corrected JSON with `python_code` and `plan`.",
                },
            ],
            temperature=0.1,
        )
        fix_raw = (fix_resp.choices[0].message.content or "").strip()
        fix_fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", fix_raw, flags=re.DOTALL)
        fix_parsed = json.loads(fix_fence.group(1) if fix_fence else fix_raw)
        code = str(fix_parsed.get("python_code") or "").strip()
        out_df, out_fig, out_txt, exec_err = _execute_analysis_code(df, code)

    if exec_err is not None:
        return AIAnalysisTurn(
            question=question,
            answer=tr(
                lang,
                f"AI 生成的分析代码执行失败：{exec_err}。你可以展开下方代码查看细节或换一种问法重试。",
                f"Generated analysis code failed: {exec_err}. Inspect the code below or rephrase your question.",
            ),
            code=code,
            error=exec_err,
        )

    # Synthesize grounded analytical interpretation strictly from executed results
    preview_records = out_df.head(15).to_dict(orient="records") if out_df is not None else []
    interp_prompt = (
        f"User Question: {question}\n"
        f"Computed `result_text`: {out_txt}\n"
        f"Computed `result_df` (top 15 rows): {json.dumps(preview_records, ensure_ascii=False, default=str)}\n\n"
        + (
            "Write a concise, insightful data analyst interpretation strictly citing the computed numbers above (in English)."
            if lang == "en"
            else "请严格基于上述实际计算出的数字，用专业简洁的简体中文给出核心结论与业务/领域建议（严禁编造未出现的数字）。"
        )
    )
    interp_resp = client.chat.completions.create(
        model=model.strip(),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior data analyst interpreting verified Python execution outputs." + skill_ctx
                ),
            },
            {"role": "user", "content": interp_prompt},
        ],
        temperature=0.2,
    )
    answer_text = (interp_resp.choices[0].message.content or "").strip()

    return AIAnalysisTurn(
        question=question,
        answer=answer_text,
        code=code,
        result_df=out_df,
        result_fig=out_fig,
        error=None,
    )
