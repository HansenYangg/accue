import os

os.environ.setdefault("ACCUE_DISABLE_CLAUDE", "1")

import pytest  # noqa: E402

from accue.schemas import Ball, TableSpec, TableState  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _pool():
    from accue.engine.search import shutdown_pool, warm_pool

    warm_pool()
    yield
    shutdown_pool()


def make_state(balls: dict[int, tuple[float, float]], group: str = "open", size: str = "9ft") -> TableState:
    return TableState(
        spec=TableSpec(size=size),
        player_group=group,
        balls=[Ball(id=i, x=x, y=y) for i, (x, y) in balls.items()],
    )
