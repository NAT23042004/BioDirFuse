import os
from pathlib import Path

from loguru import logger

from biodirfuse.config.schema import LLMConfig
from biodirfuse.preprocess.llm_refiner import LiteLLMRelationRefiner
from biodirfuse.preprocess.utils import get_raw_relations


def relation_preprocess_umls(data_path: str = "data/umls"):
    """
    Refines UMLS relations using LLM and establishes the final indexing schema.
    """
    data_dir = Path(data_path)
    raw_rel_path = data_dir / "relations.txt"
    backup_rel_path = data_dir / "relations_raw.txt"

    if not raw_rel_path.exists() and not backup_rel_path.exists():
        logger.error(f"Relations file not found at {raw_rel_path}")
        return

    # 1. Load raw relations using Hybrid Approach (Prefer backup if exists)
    logger.info("Discovering raw relations...")
    raw_relations = get_raw_relations(data_dir if not backup_rel_path.exists() else data_dir / "relations_raw.txt")
    if backup_rel_path.exists():
        with open(backup_rel_path) as f:
            raw_relations = [line.strip() for line in f if line.strip()]

    # 2. Refine with LLM (using your new Config-based refiner)
    config = LLMConfig(temperature=0.0)  # Using temperature 0 for consistency
    refiner = LiteLLMRelationRefiner(config)

    try:
        # Get refined forward relations (n)
        forward_relations = refiner.refine(raw_relations)

        # Apply the 2n + 1 schema (n forward, n reverse, 1 self-loop)
        full_schema = refiner.generate_full_schema(forward_relations)

        # 3. Backup original and save final schema to relations.txt
        if not backup_rel_path.exists():
            logger.info(f"Backing up raw relations to {backup_rel_path}")
            os.rename(raw_rel_path, backup_rel_path)
        else:
            logger.warning(f"Backup already exists at {backup_rel_path}. Skipping backup.")

        logger.info(f"Saving final schema ({len(full_schema)} relations) to {raw_rel_path}")
        with open(raw_rel_path, "w") as f:
            for rel in full_schema:
                f.write(f"{rel}\n")

        logger.success("UMLS relation preprocessing complete.")
        logger.info(f"Schema summary: {len(forward_relations)} Forward, {len(forward_relations)} Reverse, 1 Self-loop.")

    except Exception as e:
        logger.error(f"Refinement failed: {e}")


if __name__ == "__main__":
    relation_preprocess_umls()
