from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)
from backend.app.core.config import settings
from loguru import logger
import time
from concurrent.futures import ThreadPoolExecutor
import asyncio

class MilvusService:
    def __init__(self):
        self.host = settings.MILVUS_HOST
        self.port = settings.MILVUS_PORT
        self.collection_name = "video_collection"
        self.dim = 1152 # Dimension for siglip-so400m
        self.collection = None
        self.executor = ThreadPoolExecutor(max_workers=10) # For non-blocking IO

    def connect(self):
        """Connect to Milvus Database with retry logic."""
        retry_count = 3
        for i in range(retry_count):
            try:
                connections.connect("default", host=self.host, port=self.port, timeout=10)
                logger.info(f"Connected to Milvus at {self.host}:{self.port}")
                return
            except Exception as e:
                logger.warning(f"Connection attempt {i+1}/{retry_count} failed: {e}")
                if i < retry_count - 1:
                    time.sleep(5)
        
        logger.error("Failed to connect to Milvus after retries.")
        raise ConnectionError("Could not connect to Milvus")

    def create_collection(self):
        """Create collection if not exists following the specific schema."""
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
            logger.info(f"Collection {self.collection_name} already exists.")
            return

        logger.info(f"Creating collection {self.collection_name}...")
        
        # Define fields according to rules
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="video_source", dtype=DataType.VARCHAR, max_length=512, description="Video path or ID"),
            FieldSchema(name="shot_id", dtype=DataType.VARCHAR, max_length=256, description="Shot ID"),
            FieldSchema(name="frame_idx", dtype=DataType.INT64, description="Frame index"),
            FieldSchema(name="start_time", dtype=DataType.FLOAT, description="Start time in seconds"),
            FieldSchema(name="end_time", dtype=DataType.FLOAT, description="End time in seconds"),
            FieldSchema(name="visual_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim, description="SigLIP embedding"),
            FieldSchema(name="ocr_text", dtype=DataType.VARCHAR, max_length=8192, description="OCR Text"),
            FieldSchema(name="asr_text", dtype=DataType.VARCHAR, max_length=8192, description="ASR Text"),
            FieldSchema(name="detected_objects", dtype=DataType.VARCHAR, max_length=2048, description="Detected objects JSON/List"),
            FieldSchema(name="metadata", dtype=DataType.JSON, nullable=True, description="Additional metadata")
        ]
        
        schema = CollectionSchema(fields, description="Video Frames/Shots Multi-modal Collection", enable_dynamic_field=False)
        self.collection = Collection(self.collection_name, schema)
        
        # Create Indices
        self.create_index()
        logger.info(f"Collection {self.collection_name} created successfully.")

    def create_index(self):
        """Create indices for embedding and scalar fields."""
        if self.collection:
            # Visual Embedding Index (HNSW)
            index_params = {
                "metric_type": "COSINE", 
                "index_type": "HNSW",
                "params": {"M": 16, "efConstruction": 200}
            }
            self.collection.create_index(field_name="visual_embedding", index_params=index_params)
            
            # Scalar Indices (INVERTED for text search)
            self.collection.create_index(field_name="ocr_text", index_params={"index_type": "INVERTED"})
            self.collection.create_index(field_name="asr_text", index_params={"index_type": "INVERTED"})
            
            logger.info("Indices created for visual_embedding, ocr_text, and asr_text.")

    def insert_data(self, data: list):
        """
        Insert data into Milvus.
        data: list of dictionaries.
        """
        if self.collection is None:
            self.collection = Collection(self.collection_name)

        try:
            mr = self.collection.insert(data)
            self.collection.flush()
            logger.info(f"Inserted {len(data)} entities. IDs: {mr.primary_keys[:5]}...")
            return mr.primary_keys
        except Exception as e:
            logger.error(f"Failed to insert data: {e}")
            raise e

    async def search_vectors(self, vectors, top_k=10, expr=None):
        """
        Async search for similar vectors with optional filtering.
        """
        if self.collection is None:
            self.collection = Collection(self.collection_name)
        
        self.collection.load()
        
        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 128},
        }
        
        # Async execution using ThreadPoolExecutor
        loop = asyncio.get_running_loop()
        
        def _search():
            return self.collection.search(
                data=vectors, 
                anns_field="visual_embedding", 
                param=search_params, 
                limit=top_k, 
                expr=expr,
                output_fields=["video_source", "start_time", "ocr_text", "asr_text", "metadata"]
            )
            
        try:
            results = await loop.run_in_executor(self.executor, _search)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise e

# Singleton
milvus_service = MilvusService()