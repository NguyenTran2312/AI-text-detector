"""HTTP and lifecycle contracts with a fake backend; real GPU smoke is separate."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.contracts import ThresholdArtifact
from src.local_api import MAX_BODY_BYTES, MAX_TEXT_CHARS, PredictRequest, create_app
from src.serving import Prediction


class FakeDetector:
    def __init__(self):
        self.package = SimpleNamespace(
            manifest={"artifact_id": "a"*64, "model_hash": "b"*64, "selected_id": "B-seed44",
                      "runtime": {"max_len": 256}},
            threshold=ThresholdArtifact("threshold", .8, .05, "c"*64, "b"*64, {}, 1))
        self.texts = []
        self.entered, self.release = Event(), Event()
        self.block = False
        self.error = False

    def predict(self, text):
        self.texts.append(text)
        self.entered.set()
        if self.block and not self.release.wait(5):
            raise TimeoutError("test release timeout")
        if self.error:
            raise RuntimeError("PRIVATE-input-and-internal-path")
        rule = self.package.threshold
        size = len(text) + 2
        return Prediction("request", .8, int(.8 >= rule.value) if rule.mode == "threshold" else 0,
                          rule.value, size, min(size, 256), size > 256, "a"*64, "b"*64)


class LocalApiTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        self.factory = Mock(return_value=self.detector)
        self.app = create_app(Path("trusted-package"), detector_factory=self.factory)

    def client(self, lifespan=True):
        client = TestClient(self.app, base_url="http://127.0.0.1")
        return self.enterContext(client) if lifespan else client

    def test_no_load_before_lifespan_cached_load_and_shutdown(self):
        self.factory.assert_not_called()
        with TestClient(self.app, base_url="http://127.0.0.1") as client:
            for _ in range(3):
                self.assertEqual(client.post("/v1/predict", json={"text": "An English passage."}).status_code, 200)
            ready = client.get("/readyz").json()
            self.assertEqual(ready["selected_id"], "B-seed44")
            self.assertEqual(ready["threshold"], .8)
            self.assertEqual(ready["max_text_chars"], MAX_TEXT_CHARS)
            self.factory.assert_called_once_with(Path("trusted-package"))
        self.assertIsNone(self.app.state.runtime)

    def test_not_ready_and_startup_failure_have_no_fallback(self):
        client = self.client(lifespan=False)
        self.assertEqual(client.get("/healthz").status_code, 200)
        self.assertEqual(client.get("/readyz").status_code, 503)
        self.assertEqual(client.post("/v1/predict", json={"text": "valid"}).status_code, 503)
        failing = create_app("missing", detector_factory=Mock(side_effect=RuntimeError("invalid seal")))
        with self.assertRaisesRegex(RuntimeError, "invalid seal"):
            with TestClient(failing):
                pass

    def test_strict_validation_does_not_echo_private_input(self):
        client = self.client()
        values = [None, True, 17, [], "", " \n\t", "private"*(MAX_TEXT_CHARS//7+1)]
        payloads = [{"text": value} for value in values]
        payloads += [{}, {"text": "PRIVATE", "threshold": .1}, {"text": "PRIVATE", "package": "other"}, ["PRIVATE"]]
        for payload in payloads:
            with self.subTest(payload_type=type(payload).__name__):
                response = client.post("/v1/predict", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), {"error": {"code": "invalid_request"}})
        response = client.post("/v1/predict", content=b'{"text":"PRIVATE",', headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("PRIVATE", response.text)
        self.assertEqual(self.detector.texts, [])

    def test_original_text_response_identity_threshold_and_warnings(self):
        client = self.client()
        text = "  Original Unicode café\npassage.  "
        response = client.post("/v1/predict", json={"text": text})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(self.detector.texts, [text])
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["label"], "machine")
        self.assertEqual(result["threshold"], .8)
        self.assertEqual(result["artifact_id"], "a"*64)
        self.assertEqual(result["request_id"], response.headers["X-Request-ID"])
        self.assertNotIn(text, response.text)
        self.assertNotIn("text", result)
        self.assertIn("score_is_not_authorship_probability", result["warnings"])
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(client.post("/v1/predict", json={"text": "a"*MAX_TEXT_CHARS}).status_code, 200)
        self.assertIn("text_truncated_to_model_window", client.post("/v1/predict", json={"text": "a"*300}).json()["warnings"])

    def test_reject_all_rule_is_not_replaced(self):
        self.detector.package.threshold = ThresholdArtifact("reject_all", None, .05, "c"*64, "b"*64, {}, 1)
        response = self.client().post("/v1/predict", json={"text": "valid"}).json()
        self.assertIsNone(response["threshold"])
        self.assertEqual(response["prediction"], 0)
        self.assertEqual(response["threshold_mode"], "reject_all")

    def test_body_limit_including_stream_without_content_length(self):
        client = self.client()
        huge = b'{"text":"' + b'x'*MAX_BODY_BYTES + b'"}'
        for body in (huge, iter((huge[:70_000], huge[70_000:]))):
            response = client.post("/v1/predict", content=body, headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 413)
        self.assertEqual(self.detector.texts, [])

    def test_local_host_origin_content_type_encoding_and_query_policy(self):
        client = self.client()
        cases = [({"Origin": "https://external.invalid"}, 403), ({"Host": "external.invalid"}, 400),
                 ({"Content-Type": "text/plain"}, 415), ({"Content-Encoding": "gzip"}, 415)]
        for headers, status in cases:
            with self.subTest(headers=headers):
                self.assertEqual(client.post("/v1/predict", json={"text": "PRIVATE"}, headers=headers).status_code, status)
        self.assertEqual(client.post("/v1/predict?threshold=0.1", json={"text": "PRIVATE"}).status_code, 400)
        self.assertEqual(client.post("/v1/predict", content=b'{"text":"PRIVATE"}').status_code, 415)
        response = client.options("/v1/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("access-control-allow-origin", response.headers)
        self.assertEqual(self.detector.texts, [])

    def test_busy_rejects_without_queue_and_health_remains_responsive(self):
        client = self.client()
        self.detector.block = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client.post, "/v1/predict", json={"text": "first"})
            try:
                self.assertTrue(self.detector.entered.wait(3))
                second = client.post("/v1/predict", json={"text": "second"})
                self.assertEqual(second.status_code, 503)
                self.assertEqual(second.json()["error"]["code"], "inference_busy")
                self.assertEqual(second.headers["Retry-After"], "1")
                self.assertEqual(client.get("/healthz").status_code, 200)
                self.assertTrue(client.get("/readyz").json()["busy"])
                self.assertEqual(self.detector.texts, ["first"])
            finally:
                self.detector.release.set()
            self.assertEqual(first.result(3).status_code, 200)
        self.assertEqual(client.post("/v1/predict", json={"text": "third"}).status_code, 200)

    def test_worker_failure_is_redacted_and_requires_restart(self):
        self.detector.error = True
        client = self.client()
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            first = client.post("/v1/predict", json={"text": "PRIVATE"})
            second = client.post("/v1/predict", json={"text": "PRIVATE-again"})
        for response in (first, second):
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"error": {"code": "inference_unavailable"}})
        self.assertNotIn("PRIVATE", output.getvalue())
        self.assertEqual(len(self.detector.texts), 1)
        self.assertEqual(client.get("/readyz").status_code, 503)
        self.assertEqual(client.get("/healthz").status_code, 200)

    def test_cancelled_caller_does_not_release_gpu_before_completion(self):
        self.detector.block = True
        endpoint = next(route.endpoint for route in self.app.routes if route.path == "/v1/predict")
        request = SimpleNamespace(state=SimpleNamespace(request_id="id"))

        async def scenario():
            async with self.app.router.lifespan_context(self.app):
                first = asyncio.create_task(endpoint(PredictRequest(text="first"), request))
                try:
                    self.assertTrue(await asyncio.to_thread(self.detector.entered.wait, 3))
                    first.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await first
                    second = await endpoint(PredictRequest(text="second"), request)
                    self.assertEqual(second.status_code, 503)
                    self.assertEqual(self.detector.texts, ["first"])
                finally:
                    self.detector.release.set()
        asyncio.run(scenario())

    def test_contract_schema_available_without_web_ui(self):
        client = self.client()
        schema = client.get("/openapi.json").json()
        self.assertFalse(schema["components"]["schemas"]["PredictRequest"]["additionalProperties"])
        self.assertEqual(schema["components"]["schemas"]["PredictRequest"]["properties"]["text"]["maxLength"], MAX_TEXT_CHARS)
        self.assertEqual(client.get("/docs").status_code, 404)
        self.assertEqual(client.get("/redoc").status_code, 404)

    def test_launcher_fixes_loopback_single_worker_and_private_logs(self):
        from serve_api import main
        with patch("sys.argv", ["serve_api.py", "--package", "trusted-package"]), patch("uvicorn.run") as run:
            main()
        options = run.call_args.kwargs
        self.assertEqual(options["host"], "127.0.0.1")
        self.assertEqual(options["workers"], 1)
        for key in ("reload", "access_log", "proxy_headers"):
            self.assertFalse(options[key])
        with patch("sys.argv", ["serve_api.py", "--package", "trusted-package", "--port", "0"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                main()


if __name__ == "__main__":
    unittest.main()
