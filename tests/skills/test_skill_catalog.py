from __future__ import annotations

from ai_emp.agent.runtime.policies import load_node_policy
from ai_emp.skills.catalog import discover_skill_catalog, load_skill, skills_root


EXPECTED_SKILLS = {
    "dispersive_solitary",
    "logistic",
    "riccati",
    "tanh",
}


def test_skill_catalog_discovers_expected_project_skills() -> None:
    catalog = discover_skill_catalog()

    assert skills_root().exists()
    assert {entry.skill_id for entry in catalog} == EXPECTED_SKILLS
    assert all(entry.description for entry in catalog)


def test_each_skill_has_machine_config_and_body() -> None:
    for skill_id in EXPECTED_SKILLS:
        skill = load_skill(skill_id)

        assert skill.path.name == skill.config.skill_id
        assert skill.config.description
        assert skill.body
        assert skill.config.version == "1"


def test_each_top_level_skill_declares_preferred_method_id() -> None:
    expected_methods = {
        "logistic": "modified_kudryashov_logistic",
        "tanh": "tanh_sech2",
        "riccati": "general_riccati",
        "dispersive_solitary": "tanh_sech2",
    }

    for skill_id, expected_method in expected_methods.items():
        skill = load_skill(skill_id)

        assert skill.config.preferred_method_id == expected_method


def test_runtime_node_policies_live_outside_skill_packages() -> None:
    for policy_name in (
        "profile_problem.md",
        "select_and_activate_skill.md",
        "run_attempt.md",
        "evaluate_and_decide.md",
    ):
        assert load_node_policy(policy_name)
