import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from ds_project.demo import predict


class DemoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.api = "http://serving:8080/"
        self.classes = list("abcdef")
        self.image = Image.new("RGB", (45, 37))
        self.request = httpx.Request("POST", self.api + "predict")

    def test_prediction(self) -> None:
        response = httpx.Response(
            200,
            request=self.request,
            json={
                "model_name": "sample",
                "model_version": "7",
                "probabilities": [0.15, 0.02, 0.1, 0.4, 0.25, 0.08],
            },
        )
        with patch("httpx.post", return_value=response) as post:
            ranking, status = predict(self.image, self.api, self.classes)
        self.assertEqual(
            list((ranking or {}).items()),
            [("d", 0.4), ("e", 0.25), ("a", 0.15), ("c", 0.1), ("f", 0.08)],
        )
        self.assertIn("sample", status)
        self.assertIn("7", status)
        self.assertEqual(post.call_args.args, (self.api + "predict",))
        self.assertEqual(post.call_args.kwargs["timeout"], 10)
        _, data, mime = post.call_args.kwargs["files"]["file"]
        self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertEqual(mime, "image/png")

    def test_errors_clear_results(self) -> None:
        cases = [
            (httpx.ConnectError("offline"), "недоступен"),
            (httpx.ReadTimeout("timeout"), "10 секунд"),
            (httpx.Response(400, request=self.request), "отклонил"),
            (httpx.Response(502, request=self.request), "502"),
            (httpx.Response(200, request=self.request, json={}), "некорректный"),
        ]
        for reply, message in cases:
            with self.subTest(message=message), patch("httpx.post", side_effect=[reply]):
                ranking, status = predict(self.image, self.api, self.classes)
                self.assertIsNone(ranking)
                self.assertIn(message, status)

    def test_no_image(self) -> None:
        with patch("httpx.post") as post:
            ranking, status = predict(None, self.api, self.classes)
            self.assertIsNone(ranking)
            self.assertIn("PNG", status)
            post.assert_not_called()
