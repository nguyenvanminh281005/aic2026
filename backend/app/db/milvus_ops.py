from pymilvus import MilvusClient, DataType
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
        self.client = None
        self.executor = ThreadPoolExecutor(max_workers=10) # For non-blocking IO

    def connect(self):
        """Connect to Milvus Database with retry logic using MilvusClient."""
        retry_count = 3
        for i in range(retry_count):
            try:
                self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", timeout=10)
                logger.info(f"Connected to Milvus at {self.host}:{self.port}")
                return
            except Exception as e:
                logger.warning(f"Connection attempt {i+1}/{retry_count} failed: {e}")
                if i < retry_count - 1:
                    time.sleep(5)
        
        logger.error("Failed to connect to Milvus after retries.")
        raise ConnectionError("Could not connect to Milvus")

    def create_collection(self):
        """Create collection if not exists following the specific schema using MilvusClient."""
        if self.client is None:
            self.connect()

        if self.client.has_collection(self.collection_name):
            logger.info(f"Collection {self.collection_name} already exists.")
            return

        logger.info(f"Creating collection {self.collection_name}...")
        
        # Define fields using MilvusClient's schema API
        schema = self.client.create_schema(
            auto_id=True,
            enable_dynamic_field=False,
            description="Video Frames/Shots Multi-modal Collection"
        )
        
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="video_source", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="shot_id", datatype=DataType.VARCHAR, max_length=256)
        schema.add_field(field_name="frame_idx", datatype=DataType.INT64)
        schema.add_field(field_name="start_time", datatype=DataType.FLOAT)
        schema.add_field(field_name="end_time", datatype=DataType.FLOAT)
        schema.add_field(field_name="visual_embedding", datatype=DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field(field_name="ocr_text", datatype=DataType.VARCHAR, max_length=8192)
        schema.add_field(field_name="asr_text", datatype=DataType.VARCHAR, max_length=8192)
        schema.add_field(field_name="detected_objects", datatype=DataType.VARCHAR, max_length=2048)
        schema.add_field(field_name="metadata", datatype=DataType.JSON)
        
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema
        )
        
        # Create Indices
        self.create_index()
        logger.info(f"Collection {self.collection_name} created successfully.")

    def create_index(self):
        """Create indices for embedding and scalar fields using MilvusClient."""
        if self.client:
            index_params = self.client.prepare_index_params()
            
            # Visual Embedding Index (HNSW)
            index_params.add_index(
                field_name="visual_embedding",
                metric_type="COSINE", 
                index_type="HNSW",
                params={"M": 16, "efConstruction": 200}
            )
            
            # Scalar Indices (INVERTED for text search)
            index_params.add_index(
                field_name="ocr_text",
                index_type="INVERTED"
            )
            index_params.add_index(
                field_name="asr_text",
                index_type="INVERTED"
            )
            
            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            logger.info("Indices created for visual_embedding, ocr_text, and asr_text.")

    def insert_data(self, data: list):
        """
        Insert data into Milvus.
        data: list of dictionaries.
        """
        if self.client is None:
            self.connect()

        try:
            res = self.client.insert(collection_name=self.collection_name, data=data)
            self.client.flush(self.collection_name)
            logger.info(f"Inserted {len(data)} entities. IDs: {res.get('ids', [])[:5]}...")
            return res.get("ids", [])
        except Exception as e:
            logger.error(f"Failed to insert data: {e}")
            raise e

    async def search_vectors(self, vectors, top_k=10, expr=None):
        """
        Async search for similar vectors with optional filtering using MilvusClient.
        """
        if self.client is None:
            self.connect()
        
        self.client.load_collection(self.collection_name)
        
        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 128},
        }
        
        # Async execution using ThreadPoolExecutor
        loop = asyncio.get_running_loop()
        
        def _search():
            return self.client.search(
                collection_name=self.collection_name,
                data=vectors, 
                anns_field="visual_embedding", 
                search_params=search_params, 
                limit=top_k, 
                filter=expr,
                output_fields=["video_source", "shot_id", "frame_idx", "start_time", "end_time", "ocr_text", "asr_text", "detected_objects", "metadata"]
            )
            
        try:
            results = await loop.run_in_executor(self.executor, _search)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise e

# Singleton
milvus_service = MilvusService()