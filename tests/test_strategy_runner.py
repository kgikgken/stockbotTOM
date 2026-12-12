"""Claude CLI wrapper (docs/STRATEGY.md §2, T-S2). No network: a fake runner stands in."""
import json
import subprocess
import unittest

from . import _path  # noqa: F401
from stockbot.strategy import runner as rn


class FakeProc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def envelope(result, session="s-1", is_error=False):
    return json.dumps({"type": "result", "result": result, "session_id": session,
                       "is_error": is_error, "num_turns": 7, "total_cost_usd": 0.5,
                       "usage": {"input_tokens": 10}})


class Recorder:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class TestCommand(unittest.TestCase):
    def test_only_web_tools_and_no_prompts(self):
        cmd = rn.build_command(model="sonnet", max_turns=50)
        self.assertEqual(cmd[:2], ["claude", "-p"])
        i = cmd.index("--tools")
        self.assertEqual(cmd[i + 1], "WebSearch,WebFetch")
        self.assertEqual(cmd[cmd.index("--allowedTools") + 1], "WebSearch,WebFetch")
        self.assertEqual(cmd[cmd.index("--permission-mode") + 1], "dontAsk")
        self.assertIn("--strict-mcp-config", cmd)
        self.assertNotIn("--bare", cmd)  # bare mode ignores CLAUDE_CODE_OAUTH_TOKEN
        self.assertEqual(cmd[cmd.index("--model") + 1], "sonnet")

    def test_resume_and_schema(self):
        cmd = rn.build_command(resume="abc", json_schema="{}")
        self.assertEqual(cmd[cmd.index("--resume") + 1], "abc")
        self.assertIn("--json-schema", cmd)

    def test_minimal_env(self):
        env = rn.minimal_env({"PATH": "/bin", "CLAUDE_CODE_OAUTH_TOKEN": "t",
                              "WORKER_AUTH_TOKEN": "secret", "GITHUB_TOKEN": "g"})
        self.assertEqual(set(env), {"PATH", "CLAUDE_CODE_OAUTH_TOKEN"})


class TestRun(unittest.TestCase):
    def test_prompt_goes_through_stdin(self):
        rec = Recorder([FakeProc(envelope('{"a": 1}'))])
        call = rn.run_claude("PROMPT", runner=rec, workdir="/tmp", env={})
        self.assertTrue(call.ok)
        self.assertEqual(rec.calls[0][1]["input"], "PROMPT")
        self.assertEqual(call.session_id, "s-1")
        self.assertEqual(call.meta["num_turns"], 7)

    def test_timeout(self):
        rec = Recorder([subprocess.TimeoutExpired("claude", 10)])
        call = rn.run_claude("P", runner=rec, timeout_sec=600, workdir="/tmp", env={})
        self.assertFalse(call.ok)
        self.assertIn("時間切れ", call.error)

    def test_non_json_stdout(self):
        rec = Recorder([FakeProc("oops", "auth failed", 1)])
        call = rn.run_claude("P", runner=rec, workdir="/tmp", env={})
        self.assertFalse(call.ok)
        self.assertIn("auth failed", call.error)

    def test_is_error(self):
        rec = Recorder([FakeProc(envelope("rate limited", is_error=True), returncode=1)])
        call = rn.run_claude("P", runner=rec, workdir="/tmp", env={})
        self.assertFalse(call.ok)


class TestExtract(unittest.TestCase):
    def test_bare_fenced_and_surrounded(self):
        self.assertEqual(rn.extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(rn.extract_json('前置き\n```json\n{"a": {"b": 2}}\n```\n後ろ'), {"a": {"b": 2}})
        self.assertEqual(rn.extract_json('説明 {例} です。{"a": 3} おわり'), {"a": 3})
        self.assertIsNone(rn.extract_json("no json here"))

    def test_last(self):
        text = '本文 {"x": 1} 途中 ... 最後に {"verdict": "合格"}'
        self.assertEqual(rn.extract_json(text, last=True), {"verdict": "合格"})


class TestCallStage(unittest.TestCase):
    def _call(self, outputs):
        rec = Recorder(outputs)

        def call(prompt, **kw):
            return rn.run_claude(prompt, runner=rec, workdir="/tmp", env={}, **kw)
        return rec, call

    def test_valid_first_time(self):
        rec, call = self._call([FakeProc(envelope('{"ok": true}'))])
        out = rn.call_stage("P", lambda d: [] if d and d.get("ok") else ["bad"], call=call)
        self.assertTrue(out.ok)
        self.assertFalse(out.retried)
        self.assertEqual(len(rec.calls), 1)

    def test_broken_json_is_reemitted_once_in_same_session(self):
        rec, call = self._call([FakeProc(envelope("壊れた {", session="sess-9")),
                                FakeProc(envelope('{"ok": true}', session="sess-9"))])
        out = rn.call_stage("P", lambda d: [] if d and d.get("ok") else ["bad"], call=call)
        self.assertTrue(out.ok)
        self.assertTrue(out.retried)
        cmd2, kw2 = rec.calls[1]
        self.assertEqual(cmd2[cmd2.index("--resume") + 1], "sess-9")
        self.assertIn("調べ直さないでください", kw2["input"])

    def test_real_call_reuses_one_workdir_for_the_retry(self):
        rec = Recorder([FakeProc(envelope("壊れた {", session="s-2")),
                        FakeProc(envelope('{"ok": true}', session="s-2"))])
        out = rn.call_stage("P", lambda d: [] if d and d.get("ok") else ["bad"],
                            call=rn.run_claude, runner=rec, env={})
        self.assertTrue(out.ok)
        self.assertEqual(rec.calls[0][1]["cwd"], rec.calls[1][1]["cwd"])

    def test_lone_surrogate_is_replaced(self):
        rec = Recorder([FakeProc(envelope('{"a": 1}'))])
        rn.run_claude("x" + chr(0xD800) + "y", runner=rec, workdir="/tmp", env={})
        rec.calls[0][1]["input"].encode("utf-8")  # must not raise

    def test_still_invalid_after_retry(self):
        rec, call = self._call([FakeProc(envelope('{"ok": false}')), FakeProc(envelope("no"))])
        out = rn.call_stage("P", lambda d: [] if d and d.get("ok") else ["bad"], call=call)
        self.assertFalse(out.ok)
        self.assertEqual(len(rec.calls), 2)

    def test_failed_call_is_not_retried(self):
        rec, call = self._call([subprocess.TimeoutExpired("claude", 1)])
        out = rn.call_stage("P", lambda d: [], call=call)
        self.assertFalse(out.ok)
        self.assertEqual(len(rec.calls), 1)


if __name__ == "__main__":
    unittest.main()
