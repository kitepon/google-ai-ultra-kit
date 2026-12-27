#!/usr/bin/env python3
"""Typed yes/no, routing and batch judgments through the official Gemini Decisions API (stdlib only).

  decision_router.py yes-no --question Q --input TEXT [--true D --false D] [--low 0.3 --high 0.7]
  decision_router.py route --instructions I --input TEXT --criteria '{"a": "...", "b": "..."}' [--fit Q]
  decision_router.py batch --input TEXT --questions questions.json
  decision_router.py mcp          # stdio MCP server: decide_yes_no, decide_route, decide_batch

Env: GEMINI_API_KEY, DECISION_MODEL (gemini-decision-2 | gemini-decision-1), DECISION_LOW_THRESHOLD,
DECISION_HIGH_THRESHOLD, DECISION_TIMEOUT_MS. "-" as --input reads stdin.
"""
import argparse, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
TYPES = ("noul", "choice", "score")
WORKERS = 8  # parallel tool calls of the MCP server


class DecisionError(Exception):
    def __init__(self, code, message, status=None, retryable=False):
        super().__init__(message)
        self.body = {"ok": False, "code": code, "message": message, "status": status, "retryable": retryable}


class InvalidInput(DecisionError, ValueError):
    def __init__(self, message):
        super().__init__("invalid_input", message)


def _setting(value, name, default, kind):
    value = os.environ.get(name, default) if value is None else value
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise InvalidInput("%s must be a number, got %r" % (name, value))


def _thresholds(low, high):
    low = _setting(low, "DECISION_LOW_THRESHOLD", 0.3, float)
    high = _setting(high, "DECISION_HIGH_THRESHOLD", 0.7, float)
    if not 0.0 <= low < high <= 1.0:
        raise InvalidInput("thresholds must satisfy 0 <= low < high <= 1")
    return low, high


def _choice(instructions, criteria):
    if not instructions:
        raise ValueError("instructions must not be empty")
    if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255:
        raise ValueError("criteria needs 2..255 distinct options")
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _noul(instructions, true_description=None, false_description=None):
    if not instructions:
        raise ValueError("question must not be empty")
    question = {"type": "noul", "instructions": instructions}
    criteria = {k: v for k, v in (("true_description", true_description), ("false_description", false_description)) if v}
    if criteria:
        question["criteria"] = criteria
    return question


def call(input, questions, opener=urllib.request.urlopen):
    """One request. Returns (answers, model, usage, latency_ms). Never invents an answer."""
    if not input:
        raise ValueError("input must not be empty")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 1000:
        raise ValueError("questions needs 1..1000 items")
    for name, q in questions.items():
        if not isinstance(q, dict) or q.get("type") not in TYPES:
            raise ValueError("question %r: type must be one of %s" % (name, ", ".join(TYPES)))
        if q["type"] == "choice":
            _choice(q.get("instructions"), q.get("criteria"))
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise DecisionError("missing_api_key", "GEMINI_API_KEY is not set")
    model = os.environ.get("DECISION_MODEL", "gemini-decision-2")
    request = urllib.request.Request(URL, json.dumps({"model": model, "input": input, "questions": questions}).encode(),
                                     {"Content-Type": "application/json", "x-goog-api-key": key})
    timeout_ms = _setting(None, "DECISION_TIMEOUT_MS", 3000, int)
    if timeout_ms <= 0:
        raise InvalidInput("DECISION_TIMEOUT_MS must be a positive integer")
    started = time.monotonic()
    try:
        with opener(request, timeout=timeout_ms / 1000) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        e.close()
        raise DecisionError("http_error", "HTTP %d" % e.code, e.code, e.code == 429 or e.code >= 500)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise DecisionError("network_error", type(e).__name__, retryable=True)
    except (ValueError, RecursionError):
        raise DecisionError("bad_response", "response is not JSON")
    if not isinstance(data, dict):
        raise DecisionError("bad_response", "response is not an object")
    feedback = data.get("prompt_feedback") or data.get("promptFeedback") or {}
    if not isinstance(feedback, dict):
        raise DecisionError("bad_response", "prompt feedback is not an object")
    reason = feedback.get("block_reason") or feedback.get("blockReason")
    if reason:
        raise DecisionError("prompt_blocked", "prompt blocked: %s" % reason)
    answers = data.get("answers")
    if not isinstance(answers, dict) or not all(isinstance(answers.get(name), dict) for name in questions):
        raise DecisionError("bad_response", "answers are missing")
    return answers, model, data.get("usage"), int((time.monotonic() - started) * 1000)


def _probability(answer):
    p = answer.get("noul")
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise DecisionError("bad_response", "noul answer has no probability")
    return p


def yes_no(question, input, true_description=None, false_description=None, low=None, high=None, **kw):
    low, high = _thresholds(low, high)
    answers, model, _, latency = call(input, {"q": _noul(question, true_description, false_description)}, **kw)
    p = _probability(answers["q"])
    decision = True if p >= high else False if p <= low else None
    return {"ok": True, "decision": decision, "status": {True: "yes", False: "no", None: "unsettled"}[decision],
            "probability": p, "confidence": answers["q"].get("confidence"), "thresholds": {"low": low, "high": high},
            "model": model, "latency_ms": latency}


def route(instructions, input, criteria, fit_question=None, **kw):
    questions = {"route": _choice(instructions, criteria)}
    if fit_question:
        questions["fit"] = _noul(fit_question)
    answers, model, _, latency = call(input, questions, **kw)
    answer = answers["route"]
    if not isinstance(answer.get("choice"), str) or answer["choice"] not in criteria:
        raise DecisionError("bad_response", "choice is not one of the options")
    return {"ok": True, "choice": answer["choice"], "probabilities": answer.get("probabilities"),
            "confidence": answer.get("confidence"),
            "fit_probability": _probability(answers["fit"]) if fit_question else None,
            "model": model, "latency_ms": latency}


def batch(input, questions, **kw):
    answers, model, usage, latency = call(input, questions, **kw)
    return {"ok": True, "answers": answers, "usage": usage, "model": model, "latency_ms": latency}


def _tool(name, description, properties, required):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required}}


S, N, O = {"type": "string"}, {"type": "number"}, {"type": "object"}
TOOLS = {
    "decide_yes_no": (yes_no, _tool("decide_yes_no", "Calibrated yes/no/unsettled judgment about the input.",
                                    {"question": S, "input": S, "true_description": S, "false_description": S, "low": N, "high": N},
                                    ["question", "input"])),
    "decide_route": (route, _tool("decide_route", "Pick one of 2..255 described options, with probabilities.",
                                  {"instructions": S, "input": S, "criteria": O, "fit_question": S},
                                  ["instructions", "input", "criteria"])),
    "decide_batch": (batch, _tool("decide_batch", "1..1000 noul/choice/score questions over one input.",
                                  {"input": S, "questions": O}, ["input", "questions"])),
}


def _error(ident, code, message):
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}


def handle(message, stop=None):
    """One JSON-RPC message or batch -> reply, list of replies, or None. A set stop drops what has not started."""
    if not isinstance(message, list):
        return _guarded(message)
    if not message:
        return _error(None, -32600, "invalid request")
    replies = []
    for element in message:
        if stop is not None and stop.is_set():
            break
        replies.append(_guarded(element))
    return [r for r in replies if r] or None


def _guarded(message):
    try:
        return _handle_one(message)
    except Exception as e:  # one failing element must not cost the others their replies
        return _error(message.get("id"), -32603, "internal error: %s" % type(e).__name__)


def _handle_one(message):
    if not isinstance(message, dict):
        return _error(None, -32600, "invalid request")
    method = message.get("method")
    if not isinstance(method, str):
        return _error(message.get("id"), -32600, "invalid request")
    if "id" not in message:
        return None  # notification
    ident, params = message["id"], message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _error(ident, -32602, "params must be an object")
    reply = {"jsonrpc": "2.0", "id": ident}
    if method == "initialize":
        reply["result"] = {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                           "serverInfo": {"name": "decision-router", "version": "0.1.0"}}
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": [t for _, t in TOOLS.values()]}
    elif method == "tools/call":
        name, arguments = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or name not in TOOLS:
            return _error(ident, -32602, "unknown tool")
        if arguments is not None and not isinstance(arguments, dict):
            return _error(ident, -32602, "arguments must be an object")
        try:
            result = TOOLS[name][0](**(arguments or {}))
        except (TypeError, ValueError) as e:
            return _error(ident, -32602, str(e))
        except DecisionError as e:
            result = e.body
        reply["result"] = {"content": [{"type": "text", "text": json.dumps(result)}], "isError": not result["ok"]}
    else:
        return _error(ident, -32601, "method not found")
    return reply


def _calls_a_tool(message):
    return any(isinstance(m, dict) and m.get("method") == "tools/call"
               for m in (message if isinstance(message, list) else [message]))


def serve(stdin, stdout):
    """Answers until stdin ends; tool calls run in parallel. -> False when the client stopped reading."""
    lock, gone = threading.Lock(), threading.Event()

    def send(reply):
        if not reply:
            return
        with lock:
            if gone.is_set():
                return
            try:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()
            except (OSError, ValueError):
                gone.set()

    def work(message):
        send(handle(message, gone) if not gone.is_set() else None)

    pool = ThreadPoolExecutor(WORKERS)
    try:
        for line in stdin:
            if gone.is_set():
                break
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except (ValueError, RecursionError):
                send(_error(None, -32700, "parse error"))
                continue
            if _calls_a_tool(message):
                pool.submit(work, message)
            else:
                work(message)
        pool.shutdown()  # end of input: answer everything accepted
    except BaseException:
        gone.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    return not gone.is_set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("yes-no")
    p.add_argument("--question", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--true")
    p.add_argument("--false")
    p.add_argument("--low", type=float)
    p.add_argument("--high", type=float)
    p = sub.add_parser("route")
    p.add_argument("--instructions", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--criteria", required=True, help="JSON object {option: description}")
    p.add_argument("--fit", help="companion yes/no question")
    p = sub.add_parser("batch")
    p.add_argument("--input", required=True)
    p.add_argument("--questions", required=True, help="JSON file: {id: question}")
    sub.add_parser("mcp")
    args = parser.parse_args(argv)
    if args.command == "mcp":
        if not serve(sys.stdin, sys.stdout):  # keep the flush at exit from printing a broken pipe
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    try:
        text = sys.stdin.read() if args.input == "-" else args.input
        if args.command == "yes-no":
            result = yes_no(args.question, text, args.true, args.false, args.low, args.high)
        elif args.command == "route":
            result = route(args.instructions, text, json.loads(args.criteria), args.fit)
        else:
            with open(args.questions, encoding="utf-8") as f:
                result = batch(text, json.load(f))
    except (ValueError, OSError, RecursionError) as e:
        print(json.dumps({"ok": False, "code": "invalid_input", "message": str(e)}), file=sys.stderr)
        return 2
    except DecisionError as e:
        print(json.dumps(e.body), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
