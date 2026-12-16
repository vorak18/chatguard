from typing import Any

from benchmarks.load import BASE_RATES, ladder, max_sustained


def stage(rate: float, p99: float, errors: int = 0, shed: int = 0) -> dict[str, Any]:
    return {
        "target_rps": rate,
        "requests": 1000,
        "errors": errors,
        "shed": shed,
        "latency_ms": {"p99": p99},
    }


def rates_of(stages: list[dict[str, Any]]) -> list[float]:
    return [s["target_rps"] for s in stages]


def test_every_base_stage_runs_even_after_the_service_broke() -> None:
    stages = ladder(lambda rate: stage(rate, p99=1.0 if rate <= 100 else 900.0))
    assert rates_of(stages) == list(BASE_RATES) == [100, 250, 500, 1000, 2000]


def test_the_ladder_goes_higher_until_p99_or_failures_break() -> None:
    stages = ladder(lambda rate: stage(rate, p99=10.0, shed=0 if rate < 8000 else 11))
    assert rates_of(stages) == [100, 250, 500, 1000, 2000, 4000, 8000]


def test_a_slow_first_stage_is_probed_downwards_until_one_meets_the_limits() -> None:
    stages = ladder(lambda rate: stage(rate, p99=40.0 if rate <= 25 else 300.0))
    assert rates_of(stages) == [25, 50, 100, 250, 500, 1000, 2000]


def test_max_sustained_needs_low_p99_and_few_failures_including_shed() -> None:
    stages = [stage(100, 10.0), stage(250, 49.0), stage(500, 20.0, shed=1), stage(1000, 60.0)]
    assert max_sustained(stages) == 250
    assert max_sustained([stage(100, 70.0)]) is None
