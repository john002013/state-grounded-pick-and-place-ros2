import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "tool_module",
    Path(__file__).resolve().parents[1] / "src/pymoveit2/examples/tool.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_recovery_budget_is_tracked_per_task_not_per_color(monkeypatch):
    monkeypatch.setattr(module, "_call_controller", lambda *args, **kwargs: "SUCCESS")
    module._recovery_count.clear()

    module.retry_pick_func("R")
    module.retry_pick_func("R")
    assert module._recovery_count["pick:R"] == 2

    result = module.recover_func("R", "missed_grasp")
    assert "FAILED [retry_limit]" not in result

    module._recovery_count.clear()
    module.retry_pick_func("R")
    module.retry_pick_func("R")
    module.retry_pick_func("R")
    assert module._recovery_count["pick:R"] == 3

    limit_result = module.recover_func("R", "missed_grasp")
    assert "FAILED [retry_limit]" in limit_result

    module._recovery_count.clear()
    module.retry_pick_func("R")
    assert module._recovery_count["pick:R"] == 1
    assert "place:RED" not in module._recovery_count

    module.recover_func("R", "release_failed")
    assert module._recovery_count["place:R"] == 1
    assert module._recovery_count["pick:R"] == 1
