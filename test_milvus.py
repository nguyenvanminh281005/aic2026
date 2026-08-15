import sys
from backend.app.db.milvus_ops import milvus_service

milvus_service.connect()
col_name = milvus_service.collection_name
milvus_service.client.load_collection(col_name)

filter_expr = '(ocr_text like "%thanh%") or (ocr_text like "%Thanh%") or (ocr_text like "%THANH%")'
res = milvus_service.client.query(collection_name=col_name, filter=filter_expr, limit=2)
print("OR Filter:", len(res), [r.get('ocr_text') for r in res] if res else "None")

