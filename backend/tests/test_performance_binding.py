"""Independent simple endpoint/midpoint oracle through public Rust binding."""
from pathlib import Path
import math
import pytest

def test_performance_binding(runtime_core_module):
    demo = Path(__file__).resolve().parents[2] / "docs/examples/performance-demo.json"
    score = runtime_core_module.C3PerformanceScore(demo.read_text())
    assert score.version() == "performance/1"
    start = score.render_values(0.0)
    middle = score.render_values(2.0)
    end = score.render_values(4.0)
    assert [start[0], middle[0], end[0]] == pytest.approx([-0.5,-5.25,-10.0])
    assert [start[4], middle[4], end[4]] == pytest.approx([1.0,2.0,4.0])
    assert middle[5] == pytest.approx(math.pi/2)
    assert middle[6] == pytest.approx(1.0)
    assert len(score.sample(2.0)) == 40
    assert score.sample(9.0)[10:] == [0.0]*30
    with pytest.raises(ValueError):
        score.sample(float("nan"))


def test_live_performance_atomic_retarget(runtime_core_module):
    initial = [-0.5,0.2,0.0,0.0,0.0,0.0,0.9,0.8,0.35,0.1]
    live = runtime_core_module.C3PerformanceExecutor(0.0, initial)
    target = initial.copy()
    target[0] = -10.0
    target[4] = math.log(4.0)
    live.retarget(0.0,target,4.0)
    incoming = live.advance(1.0)
    bad = target.copy()
    bad[-1] = 1.2
    with pytest.raises(ValueError):
        live.retarget(1.1,bad,2.0)
    assert live.time() == 1.0
    assert live.state() == incoming
    target[0] = -2.0
    assert live.retarget(1.0,target,2.0) == incoming
    assert live.advance(3.0)[:10] == target
