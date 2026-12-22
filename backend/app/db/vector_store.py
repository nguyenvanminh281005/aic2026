"""Milvus collection holding one fused SigLIP2 + PE-Core vector (plus optional OCR/ASR text) per keyframe."""

import re
import threading

from loguru import logger
from pymilvus import DataType, MilvusClient

from backend.app.core.config import settings

FIELDS = ["frame_id", "video_id", "frame_idx", "fps"]
MAX_FRAMES_PER_VIDEO = 16384
# FLAT compares the query with every vector, so results are exact. At ~42k keyframes
# a top-100 search takes ~9.5 ms against ~2 ms for HNSW ef=800, which finds 99% of the
# exact top-100 (see scripts/run_benchmark.py). Small next to the ~110 ms of Vietnamese
# translation; switch to HNSW once the collection reaches a few hundred thousand keyframes.
INDEX_TYPE = "FLAT"
# Fused vectors (services/fusion.py) score by inner product; see FusionSpace.
METRIC = "IP"
INDEX_PARAMS = {"FLAT": {}, "HNSW": {"M": 16, "efConstruction": 200}}
SEARCH_EF = 800  # HNSW only
TEXT_FIELDS = ("ocr_text", "asr_text")
MAX_TEXT_BYTES = 8192


def like_pattern(term: str) -> str:
    """Lower-cased substring pattern with quotes, escapes and wildcards removed."""
    return " ".join(re.sub(r'[%_"\'\\]', " ", term.lower()).split())


class VectorStore:
    def __init__(self, uri: str, collection: str, dim: int, index_type: str = INDEX_TYPE):
        self.uri = uri
        self.collection = collection
        self.dim = dim
        self.index_type = index_type
        self._client: MilvusClient | None = None
        self._loaded = False
        self._lock = threading.Lock()

    @property
    def client(self) -> MilvusClient:
        with self._lock:
            if self._client is None:
                self._client = MilvusClient(uri=self.uri, timeout=30)
            return self._client

    def _ready(self) -> MilvusClient:
        client = self.client
        if not self._loaded:
            client.load_collection(self.collection)
            self._loaded = True
        return client

    def recreate(self) -> None:
        client = self.client
        if client.has_collection(self.collection):
            logger.warning(f"Dropping collection {self.collection}")
            client.drop_collection(self.collection)
        self.create()

    def create(self) -> None:
        client = self.client
        if client.has_collection(self.collection):
            return
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("frame_id", DataType.VARCHAR, max_length=32, is_primary=True)
        schema.add_field("video_id", DataType.VARCHAR, max_length=16)
        schema.add_field("frame_idx", DataType.INT64)
        schema.add_field("fps", DataType.FLOAT)
        for field in TEXT_FIELDS:
            schema.add_field(field, DataType.VARCHAR, max_length=MAX_TEXT_BYTES)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        index = client.prepare_index_params()
        index.add_index(
            "embedding", index_type=self.index_type, metric_type=METRIC, params=INDEX_PARAMS[self.index_type]
        )
        for field in ("video_id", *TEXT_FIELDS):
            index.add_index(field, index_type="INVERTED")
        client.create_collection(self.collection, schema=schema, index_params=index)
        logger.info(f"Created collection {self.collection} ({self.index_type})")

    def upsert(self, rows: list[dict]) -> None:
        self.client.upsert(self.collection, rows)

    def drop(self) -> None:
        self.client.drop_collection(self.collection)
        self._loaded = False

    def flush(self) -> None:
        self.client.flush(self.collection)

    def count(self) -> int:
        rows = self._ready().query(self.collection, filter="", output_fields=["count(*)"])
        return rows[0]["count(*)"]

    def search(self, vectors, limit: int, ef: int = SEARCH_EF) -> list[list[dict]]:
        """Nearest keyframes for each query vector, each row carrying its fused `score`."""
        params = {"ef": max(ef, limit)} if self.index_type == "HNSW" else {}
        results = self._ready().search(
            self.collection,
            data=[vector.tolist() for vector in vectors],
            anns_field="embedding",
            search_params={"metric_type": METRIC, "params": params},
            limit=limit,
            output_fields=FIELDS,
        )
        return [[{**hit["entity"], "score": hit["distance"]} for hit in hits] for hits in results]

    def search_ranges(self, vector, ranges: list[tuple[str, int, int]], limit: int = MAX_FRAMES_PER_VIDEO) -> list[dict]:
        """Keyframes inside the given (video_id, first_frame, last_frame) ranges, scored against `vector`."""
        if not ranges:
            return []
        params, clauses = {}, []
        for i, (video_id, first, last) in enumerate(ranges):
            params |= {f"v{i}": video_id, f"a{i}": first, f"b{i}": last}
            clauses.append(f"(video_id == {{v{i}}} and frame_idx >= {{a{i}}} and frame_idx <= {{b{i}}})")
        hits = self._ready().search(
            self.collection,
            data=[vector.tolist()],
            anns_field="embedding",
            filter=" or ".join(clauses),
            filter_params=params,
            search_params={"metric_type": METRIC, "params": {}},
            limit=limit,
            output_fields=FIELDS,
        )[0]
        return [{**hit["entity"], "score": hit["distance"]} for hit in hits]

    def match_text(self, field: str, term: str, limit: int) -> list[dict]:
        """Keyframes whose OCR or ASR text contains `term`, with that text included."""
        if field not in TEXT_FIELDS:
            raise ValueError(f"Unknown text field: {field}")
        pattern = like_pattern(term)
        if not pattern:
            return []
        return self._ready().query(
            self.collection,
            filter=f'{field} like "%{pattern}%"',
            output_fields=[*FIELDS, field],
            limit=limit,
        )

    def has_text(self, field: str) -> bool:
        if field not in TEXT_FIELDS:
            raise ValueError(f"Unknown text field: {field}")
        return bool(self._ready().query(self.collection, filter=f'{field} != ""', output_fields=["frame_id"], limit=1))

    def embedding_of(self, frame_id: str) -> list[float] | None:
        rows = self._ready().query(
            self.collection,
            filter="frame_id == {frame_id}",
            filter_params={"frame_id": frame_id},
            output_fields=["embedding"],
        )
        return rows[0]["embedding"] if rows else None

    def video_frames(self, video_id: str, with_embedding: bool = False) -> list[dict]:
        """Keyframes of one video in temporal order."""
        rows = self._ready().query(
            self.collection,
            filter="video_id == {video_id}",
            filter_params={"video_id": video_id},
            output_fields=FIELDS + (["embedding"] if with_embedding else []),
            limit=MAX_FRAMES_PER_VIDEO,
        )
        return sorted(rows, key=lambda row: row["frame_idx"])


vector_store = VectorStore(
    f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
    settings.COLLECTION,
    settings.fused_dim,
)
