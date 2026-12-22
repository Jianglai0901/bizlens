"""Local Markdown-based Domain Analysis Skill Manager & AI-Powered Skill Builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Optional

from bizlens.core.i18n import tr


DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[3] / "skills"


@dataclass
class AnalysisSkill:
    """Structured domain analysis skill persisted as a Git-friendly Markdown file."""

    skill_id: str
    name: str
    domain: str
    description: str
    instructions: str
    metric_hints: list[str] = field(default_factory=list)
    dimension_hints: list[str] = field(default_factory=list)
    updated_at: str = ""
    file_path: Optional[Path] = None

    def to_markdown(self) -> str:
        """Serialize skill into human-readable Markdown with clean YAML frontmatter."""
        updated = self.updated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        m_hints = ", ".join(self.metric_hints)
        d_hints = ", ".join(self.dimension_hints)
        frontmatter = "\n".join(
            [
                "---",
                f"skill_id: {self.skill_id}",
                f"name: {self.name}",
                f"domain: {self.domain}",
                f"description: {self.description}",
                f"metric_hints: {m_hints}",
                f"dimension_hints: {d_hints}",
                f"updated_at: {updated}",
                "---",
                "",
            ]
        )
        return frontmatter + self.instructions.strip() + "\n"

    @classmethod
    def from_markdown(cls, content: str, fallback_id: str = "custom_skill", file_path: Optional[Path] = None) -> "AnalysisSkill":
        """Parse a Markdown skill file with optional YAML frontmatter."""
        meta: dict[str, str] = {}
        body = content.strip()

        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", body, flags=re.DOTALL)
        if fm_match:
            fm_text, body = fm_match.group(1), fm_match.group(2).strip()
            for line in fm_text.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"').strip("'")

        raw_id = meta.get("skill_id") or fallback_id
        clean_id = slugify_skill_id(raw_id)
        m_hints = [x.strip() for x in meta.get("metric_hints", "").split(",") if x.strip()]
        d_hints = [x.strip() for x in meta.get("dimension_hints", "").split(",") if x.strip()]

        return cls(
            skill_id=clean_id,
            name=meta.get("name") or clean_id,
            domain=meta.get("domain") or "General Analytics",
            description=meta.get("description") or "Custom domain analysis skill",
            instructions=body,
            metric_hints=m_hints,
            dimension_hints=d_hints,
            updated_at=meta.get("updated_at") or "",
            file_path=file_path,
        )


def slugify_skill_id(raw: str) -> str:
    """Create a safe filesystem-friendly skill identifier."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip().lower()).strip("_")
    return slug or f"skill_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


STARTER_SKILLS: list[AnalysisSkill] = [
    AnalysisSkill(
        skill_id="ecommerce_growth_review",
        name="电商零售大盘复盘专家 (Ecommerce Growth)",
        domain="电商 / 零售 / 新消费",
        description="聚焦 GMV 黄金公式拆解、多维环比异动归因、RFM 高危沉睡 VIP 召回与帕累托爆品库存策略。",
        metric_hints=["pay_amount", "gmv", "revenue", "sales", "实付金额"],
        dimension_hints=["region", "channel", "category", "地区", "渠道", "品类"],
        instructions=(
            "## 角色定位\n"
            "你是一位资深电商商业分析专家，擅长从交易明细中快速定位营收涨跌根因并输出可直接落地的运营与货品动作。\n\n"
            "## 必查分析清单\n"
            "1. **大盘异动定位**：优先解读最新完整周期的环比涨跌幅，指出 Top 2 贡献度最高的拖累/增长维度（如地区、渠道）。\n"
            "2. **GMV 拆解归因**：判断波动是源于成交人数（流量/转化）变化，还是客单价（AOV/促销折扣）变化。\n"
            "3. **用户生命周期与召回**：重点量化【重要保持 + 重要挽留】高价值沉睡客户的规模与历史营收占比，给出分层发券策略。\n"
            "4. **货品结构健康度**：结合帕累托 ABC 结果，评估头部爆品依赖风险与 C 类长尾滞销清理建议。\n\n"
            "## 输出报告结构\n"
            "- **一、 核心诊断结论（3句话给老板看）**\n"
            "- **二、 异动归因与结构性风险**\n"
            "- **三、 P0/P1/P2 分优先级运营落地动作（含目标人群包与预期指标）**"
        ),
    ),
    AnalysisSkill(
        skill_id="product_growth_ab_expert",
        name="互联网增长与 A/B 实验专家 (Product & AB Test)",
        domain="互联网产品 / SaaS / 游戏增长",
        description="聚焦全链路转化漏斗瓶颈下钻、Cohort 留存拐点诊断以及带 SRM 防坑校验的严谨 A/B 实验推全决策。",
        metric_hints=["converted", "revenue", "pay_amount", "retention"],
        dimension_hints=["device", "channel", "user_tier", "ab_group"],
        instructions=(
            "## 角色定位\n"
            "你是一位一线互联网大厂资深产品数据分析师（Product Data Analyst），严守统计学严谨性与实验防坑原则。\n\n"
            "## 必查分析清单\n"
            "1. **实验可信度红线**：若包含 A/B 实验结果，第一步必须先确认 SRM（样本比例偏移）是否通过（p >= 0.01）；若未通过，必须强烈警示暂停采信结论。\n"
            "2. **显著性与重尾稳健性**：对比参数检验（Z/Welch-t）与非参数检验（Mann-Whitney U）结论是否一致，并评估统计功效（Power）与 95% 置信区间。\n"
            "3. **漏斗瓶颈与细分下钻**：锁定流失率最高的环节，结合设备端/渠道下钻结果提出产品交互优化方案。\n"
            "4. **留存曲线诊断**：分析次期留存衰减斜率，提出新用户 Aha Moment 激活抓手。\n\n"
            "## 输出报告结构\n"
            "- **一、 实验/增长核心结论与上线建议**\n"
            "- **二、 转化瓶颈与留存衰减根因**\n"
            "- **三、 产品迭代与下一轮 A/B 实验设计建议**"
        ),
    ),
    AnalysisSkill(
        skill_id="clinical_and_cross_sectional_analyst",
        name="截面数据与科研统计诊断专家 (Cross-Sectional & Clinical)",
        domain="医疗临床 / 科研统计 / 风控截面",
        description="适用于无时间戳的 UCI/科研/风控截面表，聚焦数据完整性审计、ANOVA/Kruskal 跨群体显著性与 Spearman 关键高危特征识别。",
        metric_hints=["target_num", "num", "target", "label", "diagnosis", "score"],
        dimension_hints=["source_dataset", "sex", "cp", "slope", "thal"],
        instructions=(
            "## 角色定位\n"
            "你是一位严谨的生物统计与截面数据分析专家，擅长从多中心科研/临床/风控截面数据中识别关键风险因子与群体异质性。\n\n"
            "## 必查分析清单\n"
            "1. **数据缺失与多中心偏差**：优先指出高缺失率字段（如缺失率 > 10% 的指标）及不同来源子数据集（如 `source_dataset`）之间的分布差异。\n"
            "2. **跨群体显著性验证**：严格引用 ANOVA F 检验与非参数 Kruskal-Wallis p 值，指出组间分化最显著的分类特征。\n"
            "3. **关键驱动特征排序**：基于 Spearman 秩相关系数识别 Top 3 正向风险因子与负向保护因子，解释其统计强度。\n"
            "4. **建模与特征工程建议**：给出缺失值填补策略、高杠杆异常值处理建议以及首选入模特征清单。\n\n"
            "## 输出报告结构\n"
            "- **一、 数据质量与多中心异质性评估**\n"
            "- **二、 核心风险/驱动因子统计证据**\n"
            "- **三、 分层干预策略与后续建模建议**"
        ),
    ),
]


class SkillManager:
    """Manage local `.md` analysis skills and generate new skills via LLM."""

    def __init__(self, skills_dir: Path | str = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir)
        try:
            self.skills_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # pip-installed layout: the repo-root skills/ dir does not exist
            # and site-packages may be read-only. Fall back to a user dir so
            # starter skills still work instead of crashing on import/use.
            self.skills_dir = Path.home() / ".bizlens" / "skills"
            self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_starter_skills()

    def _ensure_starter_skills(self) -> None:
        existing = list(self.skills_dir.glob("*.md"))
        if not existing:
            for sk in STARTER_SKILLS:
                self.save_skill(sk)

    def list_skills(self) -> list[AnalysisSkill]:
        skills: list[AnalysisSkill] = []
        for md_file in sorted(self.skills_dir.glob("*.md")):
            try:
                text = md_file.read_text(encoding="utf-8")
                skills.append(AnalysisSkill.from_markdown(text, fallback_id=md_file.stem, file_path=md_file))
            except Exception:  # noqa: BLE001
                continue
        return skills

    def get_skill(self, skill_id: str) -> Optional[AnalysisSkill]:
        for sk in self.list_skills():
            if sk.skill_id == skill_id:
                return sk
        return None

    def save_skill(self, skill: AnalysisSkill) -> Path:
        skill.skill_id = slugify_skill_id(skill.skill_id)
        skill.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        target = self.skills_dir / f"{skill.skill_id}.md"
        target.write_text(skill.to_markdown(), encoding="utf-8")
        skill.file_path = target
        return target

    def delete_skill(self, skill_id: str) -> bool:
        target = self.skills_dir / f"{slugify_skill_id(skill_id)}.md"
        if target.exists():
            target.unlink()
            return True
        return False

    def import_skill_markdown(self, filename: str, content: str) -> AnalysisSkill:
        sk = AnalysisSkill.from_markdown(content, fallback_id=Path(filename).stem)
        self.save_skill(sk)
        return sk

    def generate_skill_with_ai(
        self,
        user_goal: str,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        dataset_columns: Optional[list[str]] = None,
        lang: str = "zh",
    ) -> AnalysisSkill:
        """Call an OpenAI-compatible LLM to design, configure, and save a domain analysis Skill."""
        from openai import OpenAI

        cols_hint = ", ".join(dataset_columns[:40]) if dataset_columns else "None provided"

        system_prompt = (
            "You are a Principal Data Science Architect designing a reusable Domain Analysis Skill "
            "for the BizLens automated analytics platform.\n"
            "Return ONLY a valid JSON object (no markdown fences around the JSON) with these exact keys:\n"
            '  "skill_id": lowercase_english_slug_with_underscores,\n'
            '  "name": concise human-readable skill title,\n'
            '  "domain": industry or domain label,\n'
            '  "description": 1-sentence summary of what this skill analyzes,\n'
            '  "metric_hints": list of 1-5 preferred target/metric column names (prefer exact matches from dataset_columns if provided),\n'
            '  "dimension_hints": list of 1-6 preferred breakdown dimension column names (prefer exact matches from dataset_columns if provided),\n'
            '  "instructions": detailed Markdown SOP containing: (1) Role Persona, (2) Mandatory Analysis Checklist & Domain Red-Lines, (3) Structured Output Report Template.\n'
            + (
                "Write name, domain, description, and instructions in crisp professional English."
                if lang == "en"
                else "请使用专业、精炼的简体中文撰写 name、domain、description 与 instructions（skill_id 保持英文下划线格式）。"
            )
        )
        user_prompt = (
            f"User Skill Requirement:\n{user_goal.strip()}\n\n"
            f"Current Dataset Columns (if available): {cols_hint}"
        )

        if not api_key.strip():
            raise ValueError("未配置 API Key，无法调用 AI 生成 Skill")
        client = OpenAI(
            api_key=api_key.strip(),
            base_url=base_url.strip() or None,
            timeout=60.0,
            max_retries=1,
        )
        resp = client.chat.completions.create(
            model=model.strip(),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        raw_content = (resp.choices[0].message.content or "").strip()
        # Strip optional ```json ... ``` fences safely
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_content, flags=re.DOTALL)
        json_str = fence_match.group(1) if fence_match else raw_content
        parsed = json.loads(json_str)

        skill = AnalysisSkill(
            skill_id=slugify_skill_id(str(parsed.get("skill_id") or "ai_custom_skill")),
            name=str(parsed.get("name") or tr(lang, "AI 定制分析技能", "AI Custom Skill")),
            domain=str(parsed.get("domain") or tr(lang, "自定义行业", "Custom Domain")),
            description=str(parsed.get("description") or user_goal[:80]),
            metric_hints=[str(x).strip() for x in (parsed.get("metric_hints") or []) if str(x).strip()],
            dimension_hints=[str(x).strip() for x in (parsed.get("dimension_hints") or []) if str(x).strip()],
            instructions=str(parsed.get("instructions") or "").strip(),
        )
        self.save_skill(skill)
        return skill
