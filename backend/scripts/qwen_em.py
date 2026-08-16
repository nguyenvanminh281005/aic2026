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


import gc
import json

import faiss
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm


def load_rgb_image(path: Path, max_side: int | None = None) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        if max_side is not None and max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return image.copy()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def make_faiss_cosine_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    vectors = np.ascontiguousarray(l2_normalize(vectors), dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_vector_store(name: str, index, vectors: np.ndarray) -> None:
    faiss.write_index(index, str(OUTPUT_ROOT / f'{name}.faiss'))
    np.save(OUTPUT_ROOT / f'{name}_embeddings.npy', vectors.astype(np.float32))
    with (OUTPUT_ROOT / 'metadata.json').open('w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def move_batch_to_device(batch: dict, device: str, float_dtype: torch.dtype) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if value.is_floating_point():
                value = value.to(device=device, dtype=float_dtype)
            else:
                value = value.to(device=device)
        moved[key] = value
    return moved


def extract_pooled_features(output, source: str) -> torch.Tensor:
    # Transformers v4 returned a Tensor; v5 returns BaseModelOutputWithPooling.
    if torch.is_tensor(output):
        features = output
    else:
        features = getattr(output, 'pooler_output', None)
    if not torch.is_tensor(features):
        raise TypeError(
            f'{source} did not return pooled Tensor features; got {type(output).__name__}.'
        )
    if features.ndim != 2:
        raise ValueError(f'{source} returned shape {tuple(features.shape)}; expected [batch, dim].')
    return features


def release_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


print('Helpers ready.')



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

