from pathlib import Path

from src.config import get_portfolio_paths


def test_portfolio_paths_are_created_under_project_root():
    project_root = Path(__file__).resolve().parents[1]
    paths = get_portfolio_paths(project_root)

    assert paths["root"].name == "portfolio"
    assert paths["root"].parent == project_root
    assert paths["python"].parent == paths["root"]
    assert paths["r"].parent == paths["root"]
    assert paths["shared"].parent == paths["root"]
