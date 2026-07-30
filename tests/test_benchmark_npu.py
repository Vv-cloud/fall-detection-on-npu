from __future__ import annotations

import unittest

from training.benchmark_npu import summarize_profile_events


class NpuBenchmarkProfileTests(unittest.TestCase):
    def test_profile_summary_counts_cpu_and_npu_nodes(self) -> None:
        events = [
            {"cat": "Node", "name": "conv_kernel_time", "args": {"provider": "VitisAIExecutionProvider"}},
            {"cat": "Node", "name": "conv_kernel_time", "args": {"provider": "VitisAIExecutionProvider"}},
            {"cat": "Node", "name": "shape_kernel_time", "args": {"provider": "CPUExecutionProvider"}},
            {"cat": "Session", "name": "model_run", "args": {}},
        ]
        summary = summarize_profile_events(events)
        self.assertEqual(summary["npu_node_events"], 2)
        self.assertEqual(summary["cpu_node_events"], 1)
        self.assertEqual(
            summary["unique_node_counts_by_provider"],
            {"VitisAIExecutionProvider": 1, "CPUExecutionProvider": 1},
        )


if __name__ == "__main__":
    unittest.main()
