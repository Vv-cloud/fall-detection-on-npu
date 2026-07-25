"""把事件级复核样本接入固定窗口短时序判定器。

该适配器只负责按时间顺序把“已经完成单帧复核”的样本送入
``TemporalJudge``。它不决定如何融合时序结果，也不把回退后端包装成
正式后端；是否参与状态转移由调用方根据 ``TemporalDecision.is_fallback``
显式判断。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol

from fallguard.temporal import TemporalDecision, TemporalJudge


class TimestampedFeatureSample(Protocol):
    """适配器所需的最小帧样本结构。"""

    timestamp_s: float
    features: object


class ReviewedTemporalEvent(Protocol):
    """适配器所需的最小事件结构，避免反向依赖 MVP 实现。"""

    event_id: str
    frames: Sequence[TimestampedFeatureSample]
    results: Mapping[int, object]


class EventTemporalAdapter:
    """维护单个活动事件的短时序会话。

    复核线程可能暂时只返回较大的样本索引，因此这里只消费从零开始、
    连续完成复核的前缀，避免把乱序结果按错误时间顺序送进模型。MVP
    当前只允许一个活动事件；事件编号变化时会自动清空窗口。
    """

    def __init__(self, judge: TemporalJudge) -> None:
        self.judge = judge
        self._event_id: str | None = None
        self._next_sample_index = 0
        self._last_decision: TemporalDecision | None = None
        self._last_timestamp_s = -math.inf

    @property
    def processed_samples(self) -> int:
        """返回当前事件已顺序处理的复核样本数。

        该数量包含被安全去重的相同时间戳样本。
        """

        return self._next_sample_index

    @property
    def last_decision(self) -> TemporalDecision | None:
        """返回当前事件最近一次已完成的时序判定。"""

        return self._last_decision

    def reset(self, event_id: str | None = None) -> None:
        """清空上一事件状态，并可绑定新的事件编号。"""

        self.judge.reset()
        self._event_id = event_id
        self._next_sample_index = 0
        self._last_decision = None
        self._last_timestamp_s = -math.inf

    def evaluate(self, event: ReviewedTemporalEvent) -> TemporalDecision | None:
        """消费连续复核前缀，并返回当前事件最近的有效判定。"""

        if event.event_id != self._event_id:
            self.reset(event.event_id)

        while (
            self._next_sample_index < len(event.frames)
            and self._next_sample_index in event.results
        ):
            sample = event.frames[self._next_sample_index]
            timestamp_s = float(sample.timestamp_s)
            if not math.isfinite(timestamp_s):
                raise ValueError("事件帧时间戳必须是有限数值")
            if timestamp_s < self._last_timestamp_s:
                raise ValueError("事件帧时间戳必须按非递减顺序排列")
            if timestamp_s > self._last_timestamp_s:
                decision = self.judge.update(timestamp_s, sample.features)
                if decision is not None:
                    self._last_decision = decision
                self._last_timestamp_s = timestamp_s
            self._next_sample_index += 1
        return self._last_decision
