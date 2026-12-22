"""Unit tests for Domain Analysis SkillManager, Markdown round-trip, CLI, and Skill Studio UI."""

from __future__ import annotations

from pathlib import Path
from typer.testing import CliRunner

from bizlens.cli import app
from bizlens.skills.manager import AnalysisSkill, SkillManager


def test_skill_manager_crud_and_markdown_roundtrip(tmp_path: Path) -> None:
    mgr = SkillManager(skills_dir=tmp_path)
    starters = mgr.list_skills()
    assert len(starters) >= 3

    custom = AnalysisSkill(
        skill_id="cardio_risk_expert",
        name="心血管风险统计专家",
        domain="医疗临床",
        description="分析胸痛类型与年龄对心血管疾病风险的显著性影响",
        metric_hints=["target_num", "num"],
        dimension_hints=["source_dataset", "cp", "sex"],
        instructions="## 角色\n临床统计专家\n\n## 检查项\n1. 检查 ANOVA p 值\n2. 识别 Top 3 风险特征",
    )
    saved_path = mgr.save_skill(custom)
    assert saved_path.exists()

    reloaded = mgr.get_skill("cardio_risk_expert")
    assert reloaded is not None
    assert reloaded.name == "心血管风险统计专家"
    assert reloaded.metric_hints == ["target_num", "num"]
    assert "source_dataset" in reloaded.dimension_hints
    assert "ANOVA" in reloaded.instructions

    assert mgr.delete_skill("cardio_risk_expert") is True
    assert mgr.get_skill("cardio_risk_expert") is None


def test_cli_skills_command() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["skills"])
    assert result.exit_code == 0, result.output
    assert "ecommerce_growth_review" in result.output


def test_streamlit_skill_studio_view_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parents[1] / "src" / "bizlens" / "ui" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.session_state["workspace_mode"] = "skills"
    at.run()
    assert not at.exception, f"Skill Studio UI raised exception: {at.exception}"
    assert any("Skill" in s.value for s in at.subheader)

    # Toggle to English inside Skill Studio
    at.button(key="lang_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["lang"] == "en"
    assert any("Build & Configure a Custom Skill with AI" in s.value for s in at.subheader)


def test_local_ai_config_persistence(tmp_path: Path) -> None:
    from bizlens.core.local_config import (
        delete_ai_config,
        has_saved_ai_config,
        load_ai_config,
        save_ai_config,
    )

    cfg_file = tmp_path / "ai_config.json"
    assert has_saved_ai_config(cfg_file) is False

    save_ai_config(
        base_url="https://api.example.com/v1",
        model="gpt-4o-mini",
        api_key="sk-test-123",
        context="Ecommerce Q4",
        custom_path=cfg_file,
    )
    assert has_saved_ai_config(cfg_file) is True
    loaded = load_ai_config(cfg_file)
    assert loaded["base_url"] == "https://api.example.com/v1"
    assert loaded["model"] == "gpt-4o-mini"
    assert loaded["api_key"] == "sk-test-123"
    assert loaded["context"] == "Ecommerce Q4"

    assert delete_ai_config(cfg_file) is True
    assert has_saved_ai_config(cfg_file) is False


def test_ai_code_executor_sandbox() -> None:
    import pandas as pd
    from bizlens.insights.ai_analyst import _execute_analysis_code

    df = pd.DataFrame({"group": ["A", "A", "B", "B"], "score": [10.0, 20.0, 30.0, 50.0]})
    good_code = (
        "result_df = df.groupby('group', as_index=False)['score'].mean()\n"
        "result_fig = px.bar(result_df, x='group', y='score', template='plotly_white')\n"
        "result_text = f\"B mean is {result_df.loc[result_df['group']=='B', 'score'].iloc[0]:.1f}\"\n"
    )
    out_df, out_fig, out_txt, err = _execute_analysis_code(df, good_code)
    assert err is None
    assert out_df is not None and len(out_df) == 2
    assert out_fig is not None
    assert "40.0" in out_txt

    # Unsafe code must be blocked
    _, _, _, unsafe_err = _execute_analysis_code(df, "import os\nresult_text = os.getcwd()")
    assert unsafe_err is not None and "Blocked" in unsafe_err


