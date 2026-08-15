from pathlib import Path

PROJECT_ROOT = Path.cwd()
IMAGE_ROOT = PROJECT_ROOT / 'data' / 'test_images'
OUTPUT_ROOT = IMAGE_ROOT / 'embedding_compare_output'

QWEN_MODEL_NAME = 'Qwen/Qwen3-VL-Embedding-2B'
SIGLIP_MODEL_NAME = 'google/siglip2-so400m-patch14-384'

# Set to an integer for a quick subset, or None to index all images.
IMAGE_LIMIT = None

# Qwen uses dynamic visual tokens. Limiting the longest side makes testing much faster.
# Set to None to send original-resolution images to Qwen.
QWEN_IMAGE_MAX_SIDE = 768
QWEN_BATCH_SIZE = 2
SIGLIP_BATCH_SIZE = 16
SIGLIP_TEXT_MAX_LENGTH = 64
SIGLIP_QUERY_TEMPLATE = 'This is a photo of {}.'

# Keep document and query instructions fixed so both sides use the intended retrieval task.
DOC_INSTRUCTION = "Represent the user's input."          # FROZEN. Never change.
QRY_INSTRUCTION = ("Given a natural-language description of a moment in a "
                   "Vietnamese TV video, retrieve the matching video frame.")

DEFAULT_TOP_K = 5
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print('PROJECT_ROOT =', PROJECT_ROOT)
print('IMAGE_ROOT =', IMAGE_ROOT)
print('OUTPUT_ROOT =', OUTPUT_ROOT)
print('QWEN_IMAGE_MAX_SIDE =', QWEN_IMAGE_MAX_SIDE)


from sentence_transformers import SentenceTransformer

print('Loading', QWEN_MODEL_NAME, 'on', DEVICE)
qwen_model = SentenceTransformer(
    QWEN_MODEL_NAME,
    device=DEVICE,
    trust_remote_code=True,
    model_kwargs={'torch_dtype': MODEL_DTYPE},
)


def encode_qwen_images(paths: list[Path]) -> np.ndarray:
    chunks = []
    for start in tqdm(range(0, len(paths), QWEN_BATCH_SIZE), desc='Qwen image batches'):
        batch_paths = paths[start:start + QWEN_BATCH_SIZE]
        images = [load_rgb_image(path, QWEN_IMAGE_MAX_SIDE) for path in batch_paths]
        embeddings = qwen_model.encode(
            images,
            prompt=DOC_INSTRUCTION,
            batch_size=len(images),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        chunks.append(np.asarray(embeddings, dtype=np.float32))
    return l2_normalize(np.concatenate(chunks, axis=0))


qwen_image_embeddings = encode_qwen_images(image_files)
qwen_index = make_faiss_cosine_index(qwen_image_embeddings)
save_vector_store('qwen3_vl_embedding_2b', qwen_index, qwen_image_embeddings)

print('Qwen vectors =', qwen_image_embeddings.shape)
print('Qwen FAISS entries =', qwen_index.ntotal)

qwen_model.to('cpu')
release_gpu()
print('Qwen moved to CPU. GPU memory released for SigLIP2.')


import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def encode_qwen_query(query: str) -> np.ndarray:
    qwen_model.to(DEVICE)
    kwargs = {
        'batch_size': 1,
        'convert_to_numpy': True,
        'normalize_embeddings': True,
        'show_progress_bar': False,
    }
    kwargs['prompt'] = QRY_INSTRUCTION
    try:
        vector = qwen_model.encode([query], **kwargs)
    finally:
        qwen_model.to('cpu')
        release_gpu()
    return l2_normalize(np.asarray(vector, dtype=np.float32))


def format_siglip_query(query: str) -> str:
    query = query.strip()
    if not query:
        raise ValueError('SigLIP2 query must not be empty.')
    return SIGLIP_QUERY_TEMPLATE.format(query)

