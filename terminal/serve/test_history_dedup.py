"""serve/test_history_dedup.py - consecutive repeated history units collapse.

Mirrors the MBufo engine's server-side washing (openai_chat.cpp
CollapseConsecutiveRepeatedHistory): identical consecutive tool
call+result pairs (and verbatim two-step cycles) collapse to the first
occurrence plus a count note, while legitimate history - changing
results, non-consecutive repeats, different arguments, system turns,
image messages - survives untouched, and the caller's messages are
never mutated.

    python -m unittest serve.test_history_dedup -v
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import history_dedup  # noqa: E402


def pair(call_id, command, result, description=None):
    args = {"command": command}
    if description is not None:
        args["description"] = description
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "bash", "arguments": args}}]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def msg(role, content):
    return {"role": role, "content": content}


class CollapseTest(unittest.TestCase):
    def test_period1_pairs_collapse(self):
        messages = [msg("system", "sys"), msg("user", "task")]
        for i in (1, 2, 3):
            messages += pair(f"c{i}", "echo hi", "hi")
        messages.append(msg("user", "next"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 5)
        self.assertEqual(kept[2]["tool_calls"][0]["id"], "c1")
        self.assertIn("2 more time", kept[3]["content"])

    def test_plain_duplicates_collapse(self):
        messages = [msg("user", "a")] + [msg("assistant", "same")] * 3 + [msg("user", "b")]
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 3)
        self.assertTrue(kept[1]["content"].startswith("same"))
        self.assertIn("2 more time", kept[1]["content"])

    def test_nonconsecutive_preserved(self):
        messages = ([msg("user", "a")] + pair("c1", "echo hi", "hi")
                    + [msg("user", "mid")] + pair("c2", "echo hi", "hi")
                    + [msg("user", "end")])
        self.assertEqual(len(history_dedup.collapse(messages)), 7)

    def test_final_run_pair_preserved(self):
        messages = [msg("user", "a")] + pair("c1", "echo hi", "hi") + pair("c2", "echo hi", "hi")
        self.assertEqual(len(history_dedup.collapse(messages)), 5)

    def test_different_arguments_preserved(self):
        messages = ([msg("user", "a")] + pair("c1", "echo hi", "hi")
                    + pair("c2", "echo bye", "bye") + [msg("user", "b")])
        self.assertEqual(len(history_dedup.collapse(messages)), 6)

    def test_polling_changing_results_preserved(self):
        messages = [msg("user", "wait")]
        for i, res in enumerate(["M a.txt", "M b.txt", "clean"]):
            messages += pair(f"c{i}", "git status --porcelain", res)
        messages.append(msg("user", "done?"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 8)
        self.assertFalse(any("omitted by the server" in str(m.get("content")) for m in kept))

    def test_different_calls_same_result_preserved(self):
        messages = ([msg("user", "a")] + pair("c1", "echo hi", "same-output")
                    + pair("c2", "printf hi", "same-output") + [msg("user", "b")])
        self.assertEqual(len(history_dedup.collapse(messages)), 6)

    def test_argument_order_and_string_form_collapse(self):
        def pair_args(call_id, arguments):
            return [{"role": "assistant", "content": "", "tool_calls": [
                        {"id": call_id, "type": "function",
                         "function": {"name": "bash", "arguments": arguments}}]},
                    {"role": "tool", "tool_call_id": call_id, "content": "hi"}]
        messages = [msg("user", "a")]
        messages += pair_args("c1", {"command": "echo hi", "description": "x"})
        messages += pair_args("c2", '{"description":"x","command":"echo hi"}')
        messages.append(msg("user", "b"))
        self.assertEqual(len(history_dedup.collapse(messages)), 4)

    def test_description_relabel_collapses(self):
        messages = [msg("user", "a")]
        messages += pair("c1", "echo hi", "hi", description="attempt 1")
        messages += pair("c2", "echo hi", "hi", description="attempt 2")
        messages.append(msg("user", "b"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 4)
        self.assertIn("1 more time", kept[2]["content"])

    def test_parallel_batch_verbatim_collapses_subset_preserved(self):
        def parallel(id1, id2):
            return [{"role": "assistant", "content": "", "tool_calls": [
                        {"id": id1, "type": "function", "function": {"name": "bash", "arguments": {"command": "echo hi"}}},
                        {"id": id2, "type": "function", "function": {"name": "bash", "arguments": {"command": "echo bye"}}}]},
                    {"role": "tool", "tool_call_id": id1, "content": "ok"},
                    {"role": "tool", "tool_call_id": id2, "content": "ok"}]
        twice = [msg("user", "a")] + parallel("c1", "c2") + parallel("c3", "c4") + [msg("user", "b")]
        self.assertEqual(len(history_dedup.collapse(twice)), 5)
        subset = [msg("user", "a")] + parallel("c1", "c2") + pair("c3", "echo hi", "ok") + [msg("user", "b")]
        self.assertEqual(len(history_dedup.collapse(subset)), 7)

    def test_scale_200(self):
        messages = [msg("user", "task")]
        for i in range(200):
            messages += pair(f"c{i}", "echo hi", "hi")
        messages.append(msg("user", "next"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 4)
        self.assertIn("199 more time", kept[2]["content"])

    def test_final_plain_duplicates_preserved(self):
        messages = [msg("user", "a"), msg("assistant", "same"), msg("assistant", "same")]
        self.assertEqual(len(history_dedup.collapse(messages)), 3)

    def test_empty_assistant_turns_collapse(self):
        messages = [msg("user", "a"), msg("assistant", ""), msg("assistant", ""), msg("user", "b")]
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 3)
        self.assertIn("1 more time", kept[1]["content"])

    def test_system_turns_never_collapse(self):
        messages = [msg("system", "s"), msg("system", "s"), msg("user", "a")]
        self.assertEqual(len(history_dedup.collapse(messages)), 3)

    def test_image_messages_never_collapse(self):
        image = {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
        messages = [copy.deepcopy(image), copy.deepcopy(image), msg("assistant", "seen")]
        self.assertEqual(len(history_dedup.collapse(messages)), 3)

    def test_period2_cycle_collapses(self):
        messages = [msg("user", "a")]
        messages += pair("c1", "echo x", "X") + pair("c2", "echo y", "Y")
        messages += pair("c3", "echo x", "X") + pair("c4", "echo y", "Y")
        messages.append(msg("user", "b"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 6)
        self.assertIn("1 more time", kept[4]["content"])

    def test_period2_incomplete_preserved(self):
        messages = [msg("user", "a")]
        messages += pair("c1", "echo x", "X") + pair("c2", "echo y", "Y") + pair("c3", "echo x", "X")
        messages.append(msg("user", "b"))
        self.assertEqual(len(history_dedup.collapse(messages)), 8)

    def test_period2_changing_results_preserved(self):
        messages = [msg("user", "a")]
        messages += pair("c1", "echo x", "X1") + pair("c2", "echo y", "Y1")
        messages += pair("c3", "echo x", "X2") + pair("c4", "echo y", "Y2")
        messages.append(msg("user", "b"))
        self.assertEqual(len(history_dedup.collapse(messages)), 10)

    def test_trailing_whitespace_results_collapse(self):
        messages = [msg("user", "a")]
        messages += pair("c1", "echo hi", "hi\n") + pair("c2", "echo hi", "hi") + pair("c3", "echo hi", "hi \n\n")
        messages.append(msg("user", "b"))
        kept = history_dedup.collapse(messages)
        self.assertEqual(len(kept), 4)
        self.assertIn("2 more time", kept[2]["content"])

    def test_caller_messages_not_mutated(self):
        messages = [msg("user", "task")] + pair("c1", "echo hi", "hi") + pair("c2", "echo hi", "hi") + [msg("user", "next")]
        snapshot = copy.deepcopy(messages)
        history_dedup.collapse(messages)
        self.assertEqual(messages, snapshot)

    def test_rendered_prompt_keeps_one_intact_pair(self):
        from serve.frontend import ChatTemplate
        template = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
        messages = [msg("user", "task")]
        for i in (1, 2, 3):
            messages += pair(f"c{i}", "echo hi", "hi")
        messages.append(msg("user", "next"))
        kept = history_dedup.collapse(messages)
        rendered = template.render(kept, tools=None, enable_thinking=False)
        self.assertEqual(rendered.count("<tool_call>"), 1)
        self.assertEqual(rendered.count("<tool_response>"), 1)
        self.assertIn("2 more time", rendered)

    def test_disabled_by_env(self):
        messages = [msg("user", "a")] + pair("c1", "echo hi", "hi") + pair("c2", "echo hi", "hi")
        with mock.patch.dict(os.environ, {"STRATA_DEDUP_REPEATED_HISTORY": "0"}):
            self.assertIs(history_dedup.collapse(messages), messages)


if __name__ == "__main__":
    unittest.main()
