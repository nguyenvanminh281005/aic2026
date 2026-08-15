from transformers import AutoModel, AutoProcessor

print('Loading', SIGLIP_MODEL_NAME, 'on', DEVICE)
siglip_processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_NAME, use_fast=False)
siglip_model = AutoModel.from_pretrained(
    SIGLIP_MODEL_NAME,
    dtype=MODEL_DTYPE,
).eval().to(DEVICE)


def encode_siglip_images(paths: list[Path]) -> np.ndarray:
    chunks = []
    for start in tqdm(range(0, len(paths), SIGLIP_BATCH_SIZE), desc='SigLIP2 image batches'):
        batch_paths = paths[start:start + SIGLIP_BATCH_SIZE]
        images = [load_rgb_image(path) for path in batch_paths]
        inputs = siglip_processor(images=images, return_tensors='pt')
        inputs = move_batch_to_device(inputs, DEVICE, MODEL_DTYPE)
        with torch.inference_mode():
            output = siglip_model.get_image_features(**inputs)
            embeddings = extract_pooled_features(output, 'SigLIP2 image encoder')
        chunks.append(embeddings.float().cpu().numpy())
    return l2_normalize(np.concatenate(chunks, axis=0))


siglip_image_embeddings = encode_siglip_images(image_files)
siglip_index = make_faiss_cosine_index(siglip_image_embeddings)
save_vector_store('siglip2_so400m_patch14_384', siglip_index, siglip_image_embeddings)

print('SigLIP2 vectors =', siglip_image_embeddings.shape)
print('SigLIP2 FAISS entries =', siglip_index.ntotal)

siglip_model.to('cpu')
release_gpu()
print('SigLIP2 moved to CPU. Both FAISS indexes are ready.')
print('Saved vector database files under:', OUTPUT_ROOT)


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


def encode_siglip_query(query: str) -> np.ndarray:
    formatted_query = format_siglip_query(query)
    siglip_model.to(DEVICE)
    try:
        # This checkpoint uses SiglipProcessor. Match its training-time text contract explicitly.
        inputs = siglip_processor(
            text=[formatted_query],
            padding='max_length',
            truncation=True,
            max_length=SIGLIP_TEXT_MAX_LENGTH,
            return_tensors='pt',
        )
        print('SigLIP2 token shape:', tuple(inputs['input_ids'].shape))
        inputs = move_batch_to_device(inputs, DEVICE, MODEL_DTYPE)
        with torch.inference_mode():
            output = siglip_model.get_text_features(**inputs)
            vector = extract_pooled_features(output, 'SigLIP2 text encoder')
        vector = vector.float().cpu().numpy()
    finally:
        siglip_model.to('cpu')
        release_gpu()
    return l2_normalize(vector)


def faiss_search(index, query_vector: np.ndarray, top_k: int) -> list[dict]:
    top_k = min(top_k, index.ntotal)
    scores, ids = index.search(
        np.ascontiguousarray(query_vector, dtype=np.float32),
        top_k,
    )
    results = []
    for rank, (item_id, score) in enumerate(zip(ids[0], scores[0]), start=1):
        row = dict(metadata[int(item_id)])
        row.update({'rank': rank, 'score': float(score)})
        results.append(row)
    return results


def result_table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                'rank': row['rank'],
                'cosine': round(row['score'], 4),
                'file': row['relative_path'],
            }
            for row in results
        ]
    )


def show_side_by_side(query: str, qwen_results: list[dict], siglip_results: list[dict]) -> None:
    rows = max(len(qwen_results), len(siglip_results))
    fig, axes = plt.subplots(rows, 2, figsize=(14, max(4, rows * 4)), squeeze=False)
    fig.suptitle(f'Text query: {query}', fontsize=14)

    columns = [
        ('Qwen3-VL-Embedding-2B', qwen_results),
        ('SigLIP2 So400m', siglip_results),
    ]
    for col, (model_name, results) in enumerate(columns):
        for row_idx in range(rows):
            ax = axes[row_idx, col]
            ax.axis('off')
            if row_idx >= len(results):
                continue
            result = results[row_idx]
            image = load_rgb_image(Path(result['path']))
            ax.imshow(image)
            ax.set_title(
                f"{model_name} | rank {result['rank']} | cosine {result['score']:.4f}\n"
                f"{result['relative_path']}",
                fontsize=10,
            )

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.show()


def compare_models(query: str, top_k: int = DEFAULT_TOP_K) -> dict:
    query = query.strip()
    if not query:
        raise ValueError('TEXT_QUERY must not be empty.')

    print('Embedding query with Qwen...')
    qwen_query = encode_qwen_query(query)
    qwen_results = faiss_search(qwen_index, qwen_query, top_k)

    print('Embedding query with SigLIP2...')
    print('SigLIP2 text input:', format_siglip_query(query))
    siglip_query = encode_siglip_query(query)
    siglip_results = faiss_search(siglip_index, siglip_query, top_k)

    print('\nQwen results')
    display(result_table(qwen_results))
    print('\nSigLIP2 results')
    display(result_table(siglip_results))
    show_side_by_side(query, qwen_results, siglip_results)

    return {'qwen': qwen_results, 'siglip2': siglip_results}


print('Search helpers ready.')
