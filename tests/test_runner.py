import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from math_swarm_eval.gateway import Gateway, GatewayError, answer_text
from math_swarm_eval.plan import SMOKE, Config, arms
from math_swarm_eval.runner import evaluate_group, run
from math_swarm_eval.verify import Verdict

CONFIG = Config("test-model", 0.6, 50, 3, 1, 2)


def response(text="rfl"):
    return {
        "id": "resp_test", "status": "completed",
        "output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "ignore"}]},
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": text}]},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5,
                  "input_tokens_details": {"cached_tokens": 2}},
    }


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "new"
        self.verifier = Mock()
        self.verifier.provenance.return_value = {}
        self.verifier.check.side_effect = lambda p, answer: (
            Verdict("verified", "") if answer == "rfl" else Verdict("rejected", "local feedback")
        )

    def test_http_end_to_end(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer dummy-secret":
                    self.send_error(401)
                    return
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, data))
                if self.path == "/v1/conversations":
                    result = {"id": f"conv_{len(requests)}"}
                elif self.path == "/v1/responses":
                    # Only B1's first attempt fails.
                    result = response("bad" if len(requests) == 4 else "rfl")
                    result["id"] = f"resp_{len(requests)}"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            try:
                api = Gateway(f"http://127.0.0.1:{server.server_port}/v1")
                with patch.dict(os.environ, AGENTIC_API_KEY="dummy-secret"):
                    result = run(CONFIG, SMOKE[:1], api, self.verifier, self.output, "rev", 17)
            finally:
                server.shutdown()
                thread.join()
        self.verifier.preflight.assert_called_once_with(SMOKE[:1])
        self.assertEqual(len(requests), 11)  # 5 conversation creations + 6 model calls
        self.assertEqual(result["B2"]["solved"], 1)
        self.assertEqual(result["B2"]["outcomes"], {"verified": 3})
        self.assertEqual(result["B1"]["outcomes"], {"rejected": 1, "verified": 1})
        self.assertEqual(result["B1"]["reported_tokens"],
                         {"input_tokens": 20, "output_tokens": 10, "cached_tokens": 4})
        rows = [json.loads(x) for x in (self.output / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({r["request"]["conversation"] for r in rows}), 5)
        serial = [r["request"] for r in rows if r["arm"] == "B1"]
        independent = [r["request"] for r in rows if r["arm"] == "B2"]
        self.assertEqual(serial[0]["conversation"], serial[1]["conversation"])
        self.assertIn("local feedback", serial[1]["input"])
        self.assertTrue(all(r["input"] == serial[0]["input"] for r in independent))
        self.assertEqual(len({r["seed"] for r in independent}), 3)
        self.assertIn(serial[1]["seed"], {r["seed"] for r in independent})
        self.assertTrue(all(r["store"] and r["max_output_tokens"] == 50 for r in independent))
        for file in self.output.iterdir():
            self.assertNotIn("dummy-secret", file.read_text())
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["arms"], result)
        with self.assertRaises(FileExistsError):
            run(CONFIG, SMOKE[:1], api, self.verifier, self.output, "rev", 17)

    def group(self, *replies):
        gateway = Mock()
        gateway.post.side_effect = [{"id": "conv"}, *replies]
        return evaluate_group(CONFIG, gateway, self.verifier, SMOKE[0], 1, arms(CONFIG)[1],
                              0, io.StringIO())

    def test_incomplete_response_is_charged_but_never_graded(self):
        result = self.group({**response(), "status": "incomplete"}, response())
        self.verifier.check.assert_called_once_with(SMOKE[0], "rfl")
        self.assertEqual(result["reported_tokens"]["output_tokens"], 10)
        self.assertEqual(result["outcomes"], {"incomplete": 1, "verified": 1})

    def test_failed_request_is_not_retried(self):
        result = self.group(GatewayError("timeout"))
        self.assertFalse(result["solved"])
        self.assertEqual(result["requests_missing_usage"], 1)
        self.assertEqual(result["outcomes"], {"gateway_error": 1})

    def test_missing_usage_and_overrun(self):
        missing = self.group({**response(), "usage": None})
        self.assertEqual(missing["requests_missing_usage"], 1)
        zero = self.group({**response(), "usage": {"input_tokens": 0, "output_tokens": 0}})
        self.assertEqual(zero["requests_missing_usage"], 1)
        partial = self.group({**response(), "usage": {"output_tokens": 51}})
        self.assertEqual(partial["requests_over_limit"], 1)
        self.assertEqual(partial["requests_missing_usage"], 1)
        excessive = self.group({**response(), "usage": {"input_tokens": 8, "output_tokens": 51}})
        self.assertEqual(excessive["requests_over_limit"], 1)

    def test_preflight_failure_prevents_inference(self):
        api = Mock()
        self.verifier.preflight.side_effect = RuntimeError("bad verifier")
        with self.assertRaises(RuntimeError):
            run(CONFIG, SMOKE, api, self.verifier, self.output, "rev", 17)
        api.post.assert_not_called()

    def test_only_assistant_text_can_be_a_proof(self):
        self.assertEqual(answer_text(response()), "rfl")
        self.assertEqual(answer_text({"output": response()["output"][:1]}), "")
        with self.assertRaises(ValueError):
            Gateway("https://user:secret@example.org/v1")
