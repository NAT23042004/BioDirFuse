from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pandas as pd
from loguru import logger


def _deduplicate_triples(triples: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    return sorted(set(triples))


def _stratified_split(
    triples: list[tuple[str, str, str]],
    train_ratio: float = 0.7,
    valid_ratio: float = 0.2,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    relation_to_triples: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for triple in triples:
        relation_to_triples[triple[1]].append(triple)

    train: list[tuple[str, str, str]] = []
    valid: list[tuple[str, str, str]] = []
    test: list[tuple[str, str, str]] = []

    for relation in sorted(relation_to_triples):
        relation_triples = relation_to_triples[relation]
        shuffled = [relation_triples[idx] for idx in rng.permutation(len(relation_triples))]
        count = len(shuffled)

        train_count = int(count * train_ratio)
        valid_count = int(count * valid_ratio)

        if count >= 3:
            train_count = max(train_count, 1)
            valid_count = max(valid_count, 1)
        if train_count + valid_count >= count:
            valid_count = max(1 if count >= 3 else 0, count - train_count - 1)
        test_count = count - train_count - valid_count
        if count >= 3 and test_count <= 0:
            test_count = 1
            if train_count >= valid_count and train_count > 1:
                train_count -= 1
            elif valid_count > 1:
                valid_count -= 1
            else:
                train_count = max(train_count - 1, 1)
            test_count = count - train_count - valid_count

        train.extend(shuffled[:train_count])
        valid.extend(shuffled[train_count : train_count + valid_count])
        test.extend(shuffled[train_count + valid_count :])

    return np.array(train), np.array(valid), np.array(test)


def preprocess_pharmgkb(raw_path="data/pharmgkb/raw/relationships.tsv", output_dir="data/pharmgkb"):
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Loading raw PharmGKB data from {raw_path}...")
    try:
        df = pd.read_csv(raw_path, sep="\t")
    except Exception as e:
        # Raise (not return) so a missing/unreadable raw file fails loudly instead of
        # silently producing no output (or reusing a stale split).
        logger.error(f"Failed to load file: {e}")
        raise

    # Columns: Entity1_id, Entity1_name, Entity1_type, Entity2_id, Entity2_name, Entity2_type, Evidence, Association, PK, PD, PMIDs
    # We will use Entity1_id and Entity2_id as entity identifiers

    # Filter for interesting relationships and entity types
    valid_types = {"Gene", "Chemical", "Disease", "Variant", "Haplotype"}
    df = df[df["Entity1_type"].isin(valid_types) & df["Entity2_type"].isin(valid_types)]

    logger.info(f"Found {len(df)} triples after filtering for valid entity types.")

    # Create triples: (h, r, t)
    triples: list[tuple[str, str, str]] = []
    entities = set()
    forward_relations = sorted(df["Association"].unique().tolist())
    n = len(forward_relations)

    for _, row in df.iterrows():
        h = f"{row['Entity1_id']}"
        r = row["Association"]
        t = f"{row['Entity2_id']}"

        triples.append((h, r, t))
        entities.add(h)
        entities.add(t)

    unique_triples = _deduplicate_triples(triples)
    logger.info(f"Removed {len(triples) - len(unique_triples)} duplicate triples before splitting.")

    # 1. Save entities.txt
    sorted_entities = sorted(list(entities))
    with open(os.path.join(output_dir, "entities.txt"), "w") as f:
        for ent in sorted_entities:
            f.write(f"{ent}\n")
    logger.success(f"Saved {len(sorted_entities)} entities to entities.txt")

    # 2. Save relations.txt (2n + 1 schema)
    # [0, n-1]: Forward
    # [n, 2n-1]: Reverse
    # 2n: Self-loop
    with open(os.path.join(output_dir, "relations.txt"), "w") as f:
        # Forward
        for rel in forward_relations:
            f.write(f"{rel}\n")
        # Reverse
        for rel in forward_relations:
            f.write(f"rev_{rel}\n")
        # Self-loop
        f.write("self_loop\n")
    logger.success(f"Saved {2 * n + 1} relations to relations.txt")

    # 3. Stratified split data (70/20/10) with duplicate-free triples
    train, valid, test = _stratified_split(unique_triples, seed=1234)

    def save_triples(data, filename):
        with open(os.path.join(output_dir, filename), "w") as f:
            for h, r, t in data:
                f.write(f"{h}\t{r}\t{t}\n")

    save_triples(train, "train.txt")
    save_triples(valid, "valid.txt")
    save_triples(test, "test.txt")

    logger.success(
        f"Data split complete: Train={len(train)}, Valid={len(valid)}, Test={len(test)} from {len(unique_triples)} unique triples"
    )
    logger.info(f"PharmGKB preprocessing complete. Dataset ready in {output_dir}")


if __name__ == "__main__":
    preprocess_pharmgkb()
