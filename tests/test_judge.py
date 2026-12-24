"""시각을 인자로 넘기므로 5초와 15초를 실제로 기다리지 않는다."""

import pytest

from shared_shelf.judge import EventType, Judge

STEP = 0.1
HOME = (4, 1)


class Clock:
    def __init__(self, judge, now=1000.0):
        self.judge, self.now = judge, now

    def feed(self, seconds, positions):
        """seconds 동안 같은 관측을 넣는다."""
        events = []
        for _ in range(round(seconds / STEP)):
            events += self.judge.update(self.now, positions)
            self.now = round(self.now + STEP, 3)
        return events


@pytest.fixture
def hold(config):
    return config.timing.rent_seconds


@pytest.fixture
def stored(config):
    clock = Clock(Judge(config.timing, [12], stored={12: HOME}))
    assert clock.feed(1, {12: HOME}) == []
    return clock


@pytest.fixture
def rented(config):
    clock = Clock(Judge(config.timing, [12], rented=[12]))
    assert clock.feed(1, {}) == []
    return clock


def test_기준_시간_이상_안_보이면_사라진_시각으로_대여(stored, hold):
    gone = stored.now
    assert stored.feed(hold, {}) == []
    [event] = stored.feed(0.1, {})
    assert (event.type, event.at, event.estimated) == (EventType.RENTED, gone, False)
    assert stored.feed(hold * 2, {}) == []


def test_짧게_가리면_대여가_아니고_다음_대기는_처음부터_센다(stored, hold):
    for _ in range(3):
        assert stored.feed(hold - 0.5, {}) == []
        assert stored.feed(0.1, {12: HOME}) == []


def test_기준_시간_유지되면_다시_보인_시각으로_반납(rented, hold):
    back = rented.now
    assert rented.feed(hold, {12: HOME}) == []
    [event] = rented.feed(0.1, {12: HOME})
    assert (event.type, event.at, event.position) == (EventType.RETURNED, back, HOME)


def test_놓았다가_다시_가져가면_대여_유지(rented, hold):
    assert rented.feed(hold - 0.5, {12: HOME}) == []
    assert rented.feed(3, {}) == []
    assert rented.feed(hold - 0.5, {12: HOME}) == []


def test_반납_대기_중_한_프레임씩_놓쳐도_반납된다(rented, hold):
    events = []
    for _ in range(int(hold) + 1):
        events += rented.feed(0.9, {12: HOME}) + rented.feed(0.1, {})
    assert [e.type for e in events] == [EventType.RETURNED]


def test_다른_칸에서_보이면_대여가_아닌_이동(stored, hold):
    assert stored.feed(hold - 1, {}) == []
    moved = stored.now
    events = stored.feed(hold, {12: (4, 3)})
    assert [(e.type, e.at, e.position) for e in events] == [(EventType.MOVED, moved, (4, 3))]


def test_들고_지나간_칸은_이동으로_기록하지_않는다(stored):
    assert stored.feed(0.5, {12: (4, 2)}) == []
    assert stored.feed(0.5, {12: (4, 3)}) == []
    assert stored.feed(3, {12: HOME}) == []


def test_판정할_수_없는_시간은_세지_않는다(stored, hold):
    assert stored.feed(hold * 3, None) == []
    assert stored.feed(hold - 1, {}) == []
    assert stored.feed(hold * 3, None) == []
    assert stored.feed(0.5, {}) == []
    assert [e.type for e in stored.feed(1, {})] == [EventType.RENTED]


def test_관측이_끊긴_사이_사라지면_시각은_추정(stored, hold):
    stored.feed(10, None)
    seen_missing = stored.now
    [event] = stored.feed(hold + 0.1, {})
    assert event.estimated and event.at == seen_missing


def test_영상이_멈췄다_이어지면_그_사이는_세지_않는다(stored, hold):
    stored.feed(0.1, {})
    stored.now += hold * 10
    assert stored.feed(hold - 0.5, {}) == []


def test_재시작_후_없는_물품은_추정_시각으로_대여(config, hold):
    clock = Clock(Judge(config.timing, [12], stored={12: HOME}))
    [event] = clock.feed(hold + 0.1, {})
    assert (event.type, event.at, event.estimated) == (EventType.RENTED, 1000.0, True)


def test_첫_실행은_보이는_물품과_안_보이는_물품을_확인한다(config, hold):
    clock = Clock(Judge(config.timing, [12, 13]))
    assert clock.feed(hold, {12: HOME}) == []
    events = {e.marker_id: e for e in clock.feed(0.1, {12: HOME})}
    assert events[12].type is EventType.REGISTERED
    assert events[13].type is EventType.RENTED and events[13].estimated


def test_대여와_반납_기준_시간을_따로_둘_수_있다(config):
    from dataclasses import replace

    timing = replace(config.timing, rent_seconds=3, return_seconds=8)
    clock = Clock(Judge(timing, [12], stored={12: HOME}))
    clock.feed(1, {12: HOME})
    assert len(clock.feed(3.1, {})) == 1
    assert clock.feed(8, {12: HOME}) == []
    assert len(clock.feed(0.1, {12: HOME})) == 1
