import io, json, os, unittest
from unittest import mock
import helpers  # noqa: F401
import decision_router as dr


def opener(answers, seen=None, **extra):
    def open_(request, timeout):
        if seen is not None:
            seen.append((request.full_url, json.loads(request.data), dict(request.header_items())))
        return io.BytesIO(json.dumps({"answers": answers, **extra}).encode())
    return open_


@mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
class Router(unittest.TestCase):
    def test_yes_no_wire_and_band(self):
        seen = []
        for p, decision in ((0.7, True), (0.3, False), (0.5, None)):
            out = dr.yes_no("q?", "text", "yes means", "no means", opener=opener({"q": {"noul": p, "confidence": 1}}, seen))
            self.assertIs(out["decision"], decision)
        url, body, headers = seen[0]
        self.assertEqual(url, dr.URL)
        self.assertEqual(body["model"], "gemini-decision-2")
        self.assertEqual(body["questions"]["q"], {"type": "noul", "instructions": "q?",
                         "criteria": {"true_description": "yes means", "false_description": "no means"}})
        self.assertEqual(headers["X-goog-api-key"], "test-key")

    def test_route_with_fit(self):
        answers = {"route": {"choice": "a", "probabilities": {"a": 1}, "confidence": 1}, "fit": {"noul": 0.9}}
        out = dr.route("pick", "x", {"a": "A", "b": "B"}, "is it?", opener=opener(answers))
        self.assertEqual((out["choice"], out["fit_probability"]), ("a", 0.9))

    def test_invalid_input(self):
        for bad in (lambda: dr.route("i", "x", {"a": "A"}), lambda: dr.yes_no("q", "x", low=0.8, high=0.2),
                    lambda: dr.batch("x", {}), lambda: dr.batch("", {"q": {"type": "noul"}})):
            with self.assertRaises(ValueError):
                bad()
        self.assertEqual(dr.main(["route", "--instructions", "i", "--input", "x", "--criteria", "nope"]), 2)

    def test_bad_settings_are_named(self):
        for name, value in (("DECISION_TIMEOUT_MS", "3000ms"), ("DECISION_TIMEOUT_MS", "0"), ("DECISION_LOW_THRESHOLD", "low")):
            with mock.patch.dict(os.environ, {name: value}), self.assertRaises(dr.DecisionError) as caught:
                dr.yes_no("q", "x", opener=opener({"q": {"noul": 1}}))
            self.assertEqual(caught.exception.body["code"], "invalid_input")
            err = io.StringIO()
            with mock.patch.dict(os.environ, {name: value}), mock.patch("sys.stderr", err):
                self.assertEqual(dr.main(["yes-no", "--question", "q", "--input", "x"]), 2)
            self.assertIn(name, err.getvalue())

    def test_blocked_prompt_is_not_an_answer(self):
        with self.assertRaises(dr.DecisionError) as caught:
            dr.yes_no("q", "x", opener=opener({}, prompt_feedback={"block_reason": "SAFETY"}))
        self.assertEqual(caught.exception.body["code"], "prompt_blocked")

    def test_mcp(self):
        out = io.StringIO()
        dr.serve(io.StringIO('{"jsonrpc":"2.0","id":1,"method":"tools/list"}\nnot json\n'
                             '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"decide_route",'
                             '"arguments":{"instructions":"i","input":"x","criteria":{}}}}\n'), out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(replies[0]["result"]["tools"]), 3)
        self.assertEqual([r.get("error", {}).get("code") for r in replies[1:]], [-32700, -32602])

    def test_mcp_shapes(self):
        ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        self.assertIsNone(dr.handle(note))
        self.assertIsNone(dr.handle([note]))
        self.assertEqual([r["id"] for r in dr.handle([ping, note])], [1])
        for message, code in (([], -32600), (5, -32600), ({"id": 1, "method": 2}, -32600), ({**ping, "params": []}, -32602),
                              ({**ping, "method": "tools/call", "params": {"name": []}}, -32602),
                              ({**ping, "method": "tools/call", "params": {"name": "decide_batch", "arguments": [1]}}, -32602)):
            self.assertEqual(dr.handle(message)["error"]["code"], code, message)
        out = io.StringIO()
        dr.serve(io.StringIO("[" * 200000 + "]" * 200000 + "\n"), out)
        self.assertEqual(json.loads(out.getvalue())["error"]["code"], -32700)

    def test_unexpected_answer_shapes(self):
        for answers in ({"q": 1}, {"q": {"noul": True}}, []):
            with self.assertRaises(dr.DecisionError) as caught:
                dr.yes_no("q", "x", opener=opener(answers))
            self.assertEqual(caught.exception.body["code"], "bad_response")
        with self.assertRaises(dr.DecisionError):
            dr.yes_no("q", "x", opener=lambda request, timeout: io.BytesIO(b"[]"))


if __name__ == "__main__":
    unittest.main()
