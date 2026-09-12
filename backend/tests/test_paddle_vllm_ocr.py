import base64
import importlib.util
import sys
import types
import unittest

import numpy as np

if "loguru" not in sys.modules and importlib.util.find_spec("loguru") is None:
    logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        exception=lambda *args, **kwargs: None,
    )
    sys.modules["loguru"] = types.SimpleNamespace(logger=logger)

from backend.app.services.ai.paddle_vllm_ocr import PaddleVLLMOCRService


class FakeResponse:
    def __init__(self, status_code, data, text=""):
        self.status_code = status_code
        self._data = data
        self.text = text

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        pass


def make_service(**overrides):
    options = {
        "server_url": "http://127.0.0.1:62401/v1/",
        "served_model_name": "paddleocr_vl_1.6_fullft",
        "use_detector": False,
        "recognition_batch_size": 4,
        "max_new_tokens": 128,
        "max_retries": 0,
        "retry_backoff_seconds": 0,
    }
    options.update(overrides)
    return PaddleVLLMOCRService(**options)


class PaddleVLLMOCRTests(unittest.TestCase):
    def test_load_model_checks_vllm_without_loading_local_qwen(self):
        service = make_service()
        fake_session = FakeSession(
            [
                FakeResponse(
                    200,
                    {"data": [{"id": "paddleocr_vl_1.6_fullft"}]},
                )
            ]
        )
        service._create_http_session = lambda: fake_session

        service.load_model()

        self.assertTrue(service.is_loaded)
        self.assertIsNone(service.base_model)
        self.assertIsNone(service.processor)
        self.assertIsNone(service.detector)
        service.unload_model()

    def test_uses_official_ocr_prompt_and_openai_multimodal_payload(self):
        service = make_service()
        service._session = FakeSession(
            [
                FakeResponse(
                    200,
                    {"choices": [{"message": {"content": " NGOC PHUONG "}}]},
                )
            ]
        )

        text = service._recognize_one(np.zeros((32, 96, 3), dtype=np.uint8))

        self.assertEqual(text, "NGOC PHUONG")
        method, url, kwargs = service._session.calls[0]
        self.assertEqual(method, "POST")
        self.assertEqual(url, "http://127.0.0.1:62401/v1/chat/completions")
        payload = kwargs["json"]
        self.assertEqual(payload["model"], "paddleocr_vl_1.6_fullft")
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["max_tokens"], 128)
        content = payload["messages"][0]["content"]
        self.assertEqual(content[1], {"type": "text", "text": "OCR:"})
        data_url = content[0]["image_url"]["url"]
        self.assertTrue(data_url.startswith("data:image/png;base64,"))
        png = base64.b64decode(data_url.split(",", 1)[1])
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_retries_transient_server_error(self):
        service = make_service(max_retries=1)
        service._session = FakeSession(
            [
                FakeResponse(503, {}, "engine busy"),
                FakeResponse(200, {"ok": True}),
            ]
        )

        result = service._request_json("GET", f"{service.server_url}/models")

        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(service._session.calls), 2)

    def test_server_check_requires_requested_served_model(self):
        service = make_service()
        service._session = FakeSession(
            [FakeResponse(200, {"data": [{"id": "another-model"}]})]
        )

        with self.assertRaisesRegex(RuntimeError, "available models"):
            service._check_server()

    def test_remote_failure_is_not_silently_changed_to_empty_text(self):
        service = make_service()

        def fail(_crop):
            raise RuntimeError("vLLM is down")

        service._recognize_one = fail

        with self.assertRaisesRegex(RuntimeError, "vLLM is down"):
            service._recognize_batch_resilient(
                [np.zeros((8, 8, 3), dtype=np.uint8)]
            )


if __name__ == "__main__":
    unittest.main()
