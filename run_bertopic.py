"""Fit one pooled BERTopic model, rank distinct terms, and export assignments."""
import argparse
import hashlib
import importlib.metadata
import io
import zipfile
import json
import os
from collections import Counter
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from extract_data import STUDY, as_rows, tokenize, write_csv

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def embedding_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def embed_texts(texts, model_path=None):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    model = SentenceTransformer(model_path or ENCODER, revision=None if model_path else REVISION,
                                device="cpu", local_files_only=bool(model_path))
    model.eval()
    tokenizer = model.tokenizer
    payload = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    if payload != 254 or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("This model requires the 256-token MiniLM configuration with 2 special tokens")
    chunks, owners, lengths = [], [], []
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        if not ids:
            raise ValueError(f"Document {i} has no tokens")
        for start in range(0, len(ids), payload):
            content = ids[start:start + payload]
            chunks.append([tokenizer.cls_token_id, *content, tokenizer.sep_token_id])
            owners.append(i)
            lengths.append(len(content))
    summed = np.zeros((len(texts), 384), dtype=np.float64)
    for start in range(0, len(chunks), 32):
        batch = chunks[start:start + 32]
        ids = torch.full((len(batch), max(map(len, batch))), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, chunk in enumerate(batch):
            ids[i, :len(chunk)] = torch.tensor(chunk)
            mask[i, :len(chunk)] = 1
        with torch.inference_mode():
            vectors = model({"input_ids": ids, "attention_mask": mask, "token_type_ids": torch.zeros_like(ids)})["sentence_embedding"]
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1).cpu().numpy()
        for j, vec in enumerate(vectors, start):
            summed[owners[j]] += lengths[j] * vec
    return normalize(summed).astype(np.float32)


def read_baseline_embeddings(package):
    """Import only verified vectors keyed by the exact original text."""
    with zipfile.ZipFile(package) as z:
        source = z.read("analysis/corpus.json")
        manifest = json.loads(z.read("bertopic_run/embedding_manifest.json"))
        if (manifest["corpus_sha256"] != hashlib.sha256(source).hexdigest()
                or manifest["model"] != ENCODER or manifest["revision"] != REVISION):
            raise ValueError("Baseline embedding metadata does not match its corpus or encoder")
        texts = json.loads(source)["texts"]
        with np.load(io.BytesIO(z.read("bertopic_run/embeddings.npz")), allow_pickle=False) as arrays:
            old = arrays["embeddings"]
        if old.shape != (len(texts), 384) or not np.isfinite(old).all():
            raise ValueError("Baseline embedding array is invalid")
        return {embedding_key(t): v for t, v in zip(texts, old)}


def load_embeddings(rows, cache, model_path, baseline_package):
    keys = [embedding_key(r["text"]) for r in rows]
    model_id = str(model_path.resolve()) if model_path else f"{ENCODER}@{REVISION}"
    if model_path:
        weights = model_path / "model.safetensors"
        if not weights.is_file():
            raise ValueError("--model-path must point to a local MiniLM checkpoint containing model.safetensors")
        files = sorted(p for p in model_path.rglob("*")
                       if p.is_file() and p.suffix in {".json", ".txt", ".safetensors"})
        fingerprint = hashlib.sha256()
        for p in files:
            fingerprint.update(str(p.relative_to(model_path)).encode())
            fingerprint.update(hashlib.sha256(p.read_bytes()).digest())
        digest = fingerprint.hexdigest()
        model_id += "@" + digest
        if baseline_package:
            expected_weights = json.loads((STUDY / "encoder_weights.json").read_text())["sha256"]
            if hashlib.sha256(weights.read_bytes()).hexdigest() != expected_weights:
                raise ValueError("The local MiniLM weights do not match the pinned baseline encoder")
    previous = read_baseline_embeddings(baseline_package) if baseline_package else {}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if z["encoder"].item() != model_id:
                raise ValueError("Embedding cache was built with another encoder; use a fresh cache")
            if z["embeddings"].shape != (len(z["keys"]), 384):
                raise ValueError("Invalid embedding cache shape")
            previous.update(zip(z["keys"].tolist(), z["embeddings"]))
    missing = list(dict.fromkeys(k for k in keys if k not in previous))
    if missing:
        texts = {k: r["text"] for k, r in zip(keys, rows)}
        previous.update(zip(missing, embed_texts([texts[k] for k in missing], str(model_path) if model_path else None)))
    embedding = np.stack([previous[k] for k in keys])
    if not np.isfinite(embedding).all() or not np.allclose(np.linalg.norm(embedding, axis=1), 1):
        raise ValueError("Document embeddings are not finite unit vectors")
    if missing or not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as f:
            np.savez_compressed(f, encoder=model_id, keys=np.array(list(previous)), embeddings=np.stack(list(previous.values())))
    return embedding, model_id


def unique_terms(weights, vocabulary, aliases, excluded, n_words):
    # First smooth and normalize topic c-TF-IDF weights. Then consolidate aliases
    # for presentation, without changing the fitted vocabulary or assignments.
    beta = weights + 1e-12
    beta /= beta.sum(axis=1, keepdims=True)
    names = sorted({aliases.get(term, term) for term in vocabulary})
    index = {term: i for i, term in enumerate(names)}
    grouped = np.zeros((len(beta), len(names)))
    for j, term in enumerate(vocabulary):
        grouped[:, index[aliases.get(term, term)]] += beta[:, j]
    owners = grouped.argmax(axis=0)
    result = []
    for t, p in enumerate(grouped):
        q = (grouped.sum(axis=0) - p) / (len(beta) - 1)
        contribution = p * np.log(p / q)
        picks = np.array([i for i, word in enumerate(names) if owners[i] == t and word not in excluded and contribution[i] > 0], dtype=int)
        if len(picks) < n_words:
            raise ValueError(f"Topic {t + 1} has only {len(picks)} eligible distinct terms; requested {n_words}")
        for rank, j in enumerate(picks[np.argsort(-contribution[picks])[:n_words]], 1):
            result.append({"topic": t + 1, "rank": rank, "term": names[j],
                           "kl_contribution": float(contribution[j])})
    return result


def align_topics(raw_labels, rows, reference, n_topics):
    if not reference:
        return np.arange(n_topics), 0
    counts = np.zeros((n_topics, n_topics), dtype=int)
    for raw, row in zip(raw_labels, rows):
        if row["doi"] in reference:
            counts[reference[row["doi"]] - 1, raw] += 1
    i, j = linear_sum_assignment(-counts)
    perm = np.empty(n_topics, dtype=int)
    perm[i] = j
    return perm, int(counts[i, j].sum())


def fit_one(seed, embeddings, docs, vocabulary, n_topics):
    from bertopic import BERTopic
    from bertopic.backend import BaseEmbedder
    from bertopic.vectorizers import ClassTfidfTransformer
    from umap import UMAP

    model = BERTopic(
        embedding_model=BaseEmbedder(),
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                        random_state=seed, n_jobs=1),
        hdbscan_model=KMeans(n_clusters=n_topics, n_init=20, max_iter=300, random_state=seed),
        vectorizer_model=CountVectorizer(vocabulary={w: j for j, w in enumerate(vocabulary)},
                                         token_pattern=r"(?u)\b[a-z]{3,}\b", lowercase=False),
        ctfidf_model=ClassTfidfTransformer(), top_n_words=50,
        calculate_probabilities=False, verbose=False,
    )
    labels, _ = model.fit_transform(docs, embeddings=embeddings)
    labels = np.asarray(labels, dtype=int)
    if set(labels) != set(range(n_topics)):
        raise ValueError("Fit did not produce every requested topic")
    return labels, model.c_tf_idf_.toarray()


def run(args):
    rows = sorted((json.loads(s) for s in args.corpus.read_text(encoding="utf-8").splitlines() if s.strip()),
                  key=lambda r: r["doi"])
    dois = {r["doi"] for r in rows}
    if len(dois) != len(rows) or len(rows) < max(16, args.topics + 1) or args.topics < 2 or args.words < 1:
        raise ValueError("Require unique DOIs, at least 16 documents, at least 2 topics and a positive term count")
    reference, reference_words = {}, {}
    seeds = [args.seed]
    if args.study:
        expected = {r["doi"]: r for r in as_rows(STUDY / "roster.csv")}
        if (dois != expected.keys() or args.topics != 10 or args.words != 20
                or any(str(r[f"rank_{w}"] or "") != expected[r["doi"]][f"rank_{w}"] for r in rows for w in ("d1", "d2"))):
            raise ValueError("--study requires the complete 177-article roster, exact list membership, 10 topics and 20 terms")
        reference = {r["doi"]: int(r["topic"]) for r in as_rows(STUDY / "reference_assignments.csv")}
        reference_words = {int(r["topic"]): set(r["terms"].split(", ")) for r in as_rows(STUDY / "reference_terms.csv")}
        seeds = [10, *range(1, 10)]
    cfg = json.loads((STUDY / "preprocessing.json").read_text())
    stop = set(cfg["stopwords"])
    tokens = [tokenize(r["text"], stop, cfg["normalization"]) for r in rows]
    docs = [" ".join(t) for t in tokens]
    vocabulary = CountVectorizer(analyzer=lambda x: x, min_df=3, max_df=.85,
                                 dtype=np.int32).fit(tokens).get_feature_names_out()
    embeddings, model_id = load_embeddings(rows, args.cache or args.output / "embeddings.npz", args.model_path, args.baseline_package)
    best, diagnostics = None, []
    for seed in seeds:
        with threadpool_limits(limits=1):
            raw, weights = fit_one(seed, embeddings, docs, vocabulary, args.topics)
        perm, matched = align_topics(raw, rows, reference, args.topics)
        terms = unique_terms(weights[perm], vocabulary, cfg["display_map"],
                             set(cfg["display_exclude"]), args.words)
        labels = np.argsort(perm)[raw] + 1
        retained = sum(r["term"] in reference_words.get(r["topic"], ()) for r in terms)
        diagnostics.append({"seed": seed, "retained_terms": retained, "matched_reference_assignments": matched})
        print(f"Fitted seed {seed}: {retained} retained terms; {matched} matched reference assignments", flush=True)
        quality = retained, matched, seed == 10
        if best is None or quality > best[0]:
            best = quality, seed, labels, terms
    _, seed, labels, terms = best
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    assignments = [{k: v for k, v in row.items() if k != "text"} | {"topic": int(t)} for row, t in zip(rows, labels)]
    counts = Counter(labels.tolist())
    topics = [{"topic": i, "document_count": counts[i],
               "terms": ", ".join(r["term"] for r in terms if r["topic"] == i)}
              for i in range(1, args.topics + 1)]
    windows = []
    for w in ("d1", "d2"):
        subset = [a for a in assignments if a[f"rank_{w}"]]
        write_csv(output / f"{w}_assignments.csv", sorted(subset, key=lambda a: a[f"rank_{w}"]), list(assignments[0]))
        counts_w = Counter(a["topic"] for a in subset)
        for i in range(1, args.topics + 1):
            windows.append({"window": w, "topic": i, "articles": counts_w[i], "window_articles": len(subset),
                            "share": counts_w[i] / len(subset) if subset else None})
    for name, values in (("assignments", assignments), ("topics", topics), ("topic_terms", terms),
                         ("window_topic_summary", windows), ("seed_diagnostics", diagnostics)):
        write_csv(output / f"{name}.csv", values, list(values[0]))
    manifest = {
        "model": model_id, "study_roster": args.study, "selected_seed": seed, "document_count": len(rows),
        "topics": args.topics, "terms_per_topic": args.words,
        "baseline_embeddings": bool(args.baseline_package),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "versions": {k: importlib.metadata.version(k) for k in ("bertopic", "umap-learn", "scikit-learn",
                      "numpy", "scipy", "sentence-transformers", "transformers", "torch")},
        "seed_diagnostics": diagnostics,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(assignments)} assignments and {len(terms)} distinct topic terms (seed {seed})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/run"))
    p.add_argument("--topics", type=int, default=10)
    p.add_argument("--words", type=int, default=20)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--study", action="store_true", help="Refit and align the expanded study across seeds 1–10")
    p.add_argument("--cache", type=Path, help="Optional path to reuse local document embeddings")
    p.add_argument("--baseline-package", type=Path, help="Verify and reuse matching vectors from the original research package")
    p.add_argument("--model-path", type=Path, help="Optional local copy of the pinned MiniLM checkpoint")
    run(p.parse_args())


if __name__ == "__main__":
    main()
