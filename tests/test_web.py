"""Same-origin/static contracts. Rendering and interactive UI are checked in a browser."""
import unittest
from html.parser import HTMLParser
from unittest.mock import Mock

from fastapi.testclient import TestClient
from src.local_api import create_app
from tests.test_local_api import FakeDetector


class WebTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        self.factory = Mock(return_value=self.detector)
        self.app = create_app("trusted", detector_factory=self.factory)
        self.client = self.enterContext(TestClient(self.app, base_url="http://127.0.0.1:8000"))

    def test_home_and_assets_have_local_security_headers(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn('lang="vi"', home.text)
        self.assertIn('id="input-text"', home.text)
        self.assertIn('id="truncation-alert"', home.text)
        self.assertIn("không phải xác suất", home.text)
        self.assertIn("text/html", home.headers["content-type"])
        for path in ("/", "/assets/styles.css", "/assets/app.mjs", "/assets/client.mjs", "/assets/presentation.mjs"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertIn("connect-src 'self'", response.headers["content-security-policy"])
                self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
                self.assertEqual(response.headers["referrer-policy"], "no-referrer")
        self.assertEqual(self.detector.texts, [])

    def test_same_origin_prediction_is_allowed_without_cors(self):
        response = self.client.post("/v1/predict", json={"text": "Original English text."}, headers={"Origin": "http://127.0.0.1:8000"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.detector.texts, ["Original English text."])
        self.assertNotIn("access-control-allow-origin", response.headers)
        self.assertEqual(self.client.get("/readyz", headers={"Origin": "http://127.0.0.1:8000"}).status_code, 200)

    def test_label_is_primary_score_is_collapsed_and_identifiers_are_absent(self):
        class Regions(HTMLParser):
            def __init__(self):
                super().__init__()
                self.depth=0
                self.regions={}
            def handle_starttag(self,tag,attrs):
                if tag=="details": self.depth+=1
                element_id=dict(attrs).get("id")
                if element_id: self.regions[element_id]=self.depth>0
            def handle_endtag(self,tag):
                if tag=="details": self.depth-=1
        html=self.client.get("/").text
        regions=Regions(); regions.feed(html)
        self.assertFalse(regions.regions["decision-label"])
        self.assertTrue(regions.regions["full-score-detail"])
        self.assertTrue(regions.regions["threshold-value"])
        for name in ("Request ID", "Artifact ID", "Model hash", "request-detail", "artifact-detail", "model-detail", "score-meter"):
            self.assertNotIn(name,html)

    def test_other_ports_hosts_schemes_and_null_origin_are_blocked(self):
        for origin in ("null", "http://127.0.0.1:8001", "https://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:8000.attacker.invalid", "https://external.invalid"):
            with self.subTest(origin=origin):
                response = self.client.post("/v1/predict", json={"text": "PRIVATE"}, headers={"Origin": origin})
                self.assertEqual(response.status_code, 403)
                self.assertNotIn("PRIVATE", response.text)
        self.assertEqual(self.detector.texts, [])

    def test_static_paths_cannot_expose_code_or_checkpoints(self):
        for path in ("/assets/../src/local_api.py", "/assets/%2e%2e/src/local_api.py", "/assets/detector.pt", "/assets/.git/config", "/src/local_api.py"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_static_home_can_be_constructed_without_loading_model(self):
        factory = Mock(side_effect=AssertionError("must not load"))
        app = create_app("missing", detector_factory=factory)
        client = TestClient(app, base_url="http://127.0.0.1")
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/readyz").status_code, 503)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
