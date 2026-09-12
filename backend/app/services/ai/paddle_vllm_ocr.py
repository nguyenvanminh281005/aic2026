"""PP-OCRv6 detection with PaddleOCR-VL recognition served by vLLM."""

from __future__ import annotations

import base64
import gc
import io
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import numpy as np
from loguru import logger

from backend.app.services.ai.paddle_qwen_ocr import PaddleQwenOCRService


class PaddleVLLMOCRService(PaddleQwenOCRService):
    """Detect text locally, then recognize each crop through a vLLM API."""

    DEFAULT_PROMPT = "OCR:"

    def __init__(
        self,
        server_url: str,
        served_model_name: str,
        api_key: str = "EMPTY",
        request_timeout_seconds: float = 300.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        **kwargs,
    ):
        prompt_override = kwargs.pop("prompt_override", None)
        # The parent owns detection, crop preparation, and overlay caching. Its
        # local model path is deliberately unused because recognition is remote.
        super().__init__(
            model_dir=".",
            prompt_override=prompt_override or self.DEFAULT_PROMPT,
            **kwargs,
        )

        parsed_url = urlparse(server_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(
                "server_url must be an absolute HTTP(S) URL, for example "
                "http://127.0.0.1:62401/v1"
            )
        if not served_model_name.strip():
            raise ValueError("served_model_name must not be empty")
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        self.server_url = server_url.rstrip("/")
        self.served_model_name = served_model_name.strip()
        self.api_key = api_key
        self.request_timeout_seconds = request_timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._session = None

    def _create_http_session(self):
        import requests
        from requests.adapters import HTTPAdapter

        session = requests.Session()
        # This service is normally on localhost. Ignore HTTP_PROXY so the local
        # request cannot be routed through the outbound corporate proxy.
        session.trust_env = False
        session.headers.update({"Content-Type": "application/json"})
        if self.api_key:
            session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        adapter = HTTPAdapter(
            pool_connections=self.recognition_batch_size,
            pool_maxsize=self.recognition_batch_size,
            max_retries=0,
            pool_block=True,
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    @staticmethod
    def _response_detail(response: Any) -> str:
        text = getattr(response, "text", "") or ""
        return " ".join(text.split())[:500]

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        payload: dict | None = None,
        timeout_seconds: float | None = None,
    ) -> dict:
        if self._session is None:
            raise RuntimeError("vLLM HTTP session is not initialized")

        timeout = timeout_seconds or self.request_timeout_seconds
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.request(
                    method,
                    url,
                    json=payload,
                    timeout=(10.0, timeout),
                )
            except Exception as exc:
                last_error = exc
            else:
                status_code = int(response.status_code)
                if 200 <= status_code < 300:
                    try:
                        data = response.json()
                    except Exception as exc:
                        last_error = RuntimeError(
                            f"vLLM returned invalid JSON: {exc}"
                        )
                    else:
                        if not isinstance(data, dict):
                            last_error = RuntimeError(
                                f"vLLM returned {type(data).__name__}, expected JSON object"
                            )
                        else:
                            return data
                else:
                    detail = self._response_detail(response)
                    error = RuntimeError(
                        f"vLLM HTTP {status_code} from {url}: {detail}"
                    )
                    if status_code not in {408, 409, 425, 429} and status_code < 500:
                        raise error
                    last_error = error

            if attempt == self.max_retries:
                break
            delay = self.retry_backoff_seconds * (2**attempt)
            logger.warning(
                f"vLLM request failed (attempt {attempt + 1}/"
                f"{self.max_retries + 1}: {last_error!r}); retrying in "
                f"{delay:.1f}s"
            )
            if delay:
                time.sleep(delay)

        raise RuntimeError(
            f"vLLM request failed after {self.max_retries + 1} attempts: "
            f"{last_error}"
        ) from last_error

    def _check_server(self) -> None:
        data = self._request_json(
            "GET",
            f"{self.server_url}/models",
            timeout_seconds=min(30.0, self.request_timeout_seconds),
        )
        available = {
            str(item.get("id"))
            for item in data.get("data", [])
            if isinstance(item, dict) and item.get("id")
        }
        if self.served_model_name not in available:
            raise RuntimeError(
                f"vLLM model {self.served_model_name!r} is unavailable at "
                f"{self.server_url}; available models: {sorted(available)}"
            )

    def check_server(self) -> None:
        """Verify the endpoint without loading the local Paddle detector."""
        owns_session = self._session is None
        if owns_session:
            self._session = self._create_http_session()
        try:
            self._check_server()
        finally:
            if owns_session and self._session is not None:
                self._session.close()
                self._session = None

    def load_model(self):
        if self.is_loaded:
            return
        if (
            self.use_detector
            and self.detector_model_dir
            and not self.detector_model_dir.is_dir()
        ):
            raise FileNotFoundError(
                f"OCR detector directory not found: {self.detector_model_dir}"
            )

        self._session = self._create_http_session()
        try:
            self._check_server()
            if self.use_detector:
                import paddle

                paddle.set_device(self.detector_device)
                logger.info(
                    f"Loading OCR detector {self.detector_model} on "
                    f"{self.detector_device} from "
                    f"{self.detector_model_dir or 'official model cache'}; "
                    f"batch={self.detector_batch_size}, "
                    f"MKL-DNN={self.detector_enable_mkldnn}, "
                    f"CPU threads={self.detector_cpu_threads}"
                )
                try:
                    self.detector = self._create_detector()
                except Exception as exc:
                    if not self._can_retry_without_mkldnn(exc):
                        raise
                    logger.warning(
                        f"MKL-DNN detector initialization failed ({exc!r}); "
                        "retrying without MKL-DNN"
                    )
                    self.detector_enable_mkldnn = False
                    self.detector = self._create_detector()
            else:
                logger.info("Full-frame PaddleOCR-VL enabled; skipping text detection")

            # BaseAIModel uses _model only as the loaded-state marker here.
            self._model = {
                "backend": "vllm",
                "server_url": self.server_url,
                "served_model_name": self.served_model_name,
            }
            logger.info(
                f"PaddleOCR-VL recognition ready at {self.server_url}; "
                f"model={self.served_model_name}; prompt={self.prompt!r}; "
                f"concurrency={self.recognition_batch_size}"
            )
        except Exception:
            self.unload_model()
            raise

    def unload_model(self):
        had_detector = self.detector is not None
        self._model = None
        self.detector = None
        if self._session is not None:
            self._session.close()
            self._session = None
        self.reset_overlay_cache()
        gc.collect()
        if not had_detector:
            return
        try:
            import paddle

            if paddle.device.is_compiled_with_cuda():
                paddle.device.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass

    def _crop_data_url(self, crop_bgr: np.ndarray) -> str:
        image = self._prepare_model_image(crop_bgr)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _completion_text(data: dict) -> str:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected vLLM chat completion response: {data}"
            ) from exc

        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ).strip()
        raise RuntimeError(
            f"Unexpected vLLM completion content type: {type(content).__name__}"
        )

    def _recognize_one(self, crop_bgr: np.ndarray) -> str:
        payload = {
            "model": self.served_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._crop_data_url(crop_bgr)},
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": self.max_new_tokens,
        }
        data = self._request_json(
            "POST",
            f"{self.server_url}/chat/completions",
            payload=payload,
        )
        return self._completion_text(data)

    def _recognize_batch(self, crops_bgr: list[np.ndarray]) -> list[str]:
        if not crops_bgr:
            return []
        workers = min(self.recognition_batch_size, len(crops_bgr))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # executor.map preserves input order while vLLM dynamically batches
            # the concurrently arriving requests on its GPU.
            return list(executor.map(self._recognize_one, crops_bgr))

    def _recognize_batch_resilient(
        self,
        crops_bgr: list[np.ndarray],
    ) -> list[str]:
        # Each remote request already retries independently. Do not convert a
        # persistent failure to an empty OCR string, because that would mark an
        # incomplete per-video Parquet as successfully finished.
        return self._recognize_batch(crops_bgr)
