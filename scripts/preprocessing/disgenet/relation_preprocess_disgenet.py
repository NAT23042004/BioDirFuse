from pathlib import Path

from loguru import logger

from biodirfuse.config.schema import LLMConfig
from biodirfuse.preprocess.llm_refiner import LiteLLMRelationRefiner
from biodirfuse.preprocess.utils import get_raw_relations


def relation_preprocess_disgenet(data_path: str = "data/Disease-Gene"):
    """
    Refines Disease-Gene (DisGeNet) relations using LLM and establishes the final indexing schema.
    """
    data_dir = Path(data_path)
    final_rel_path = data_dir / "relations.txt"
    backup_rel_path = data_dir / "relations_raw.txt"

    if not data_dir.exists():
        logger.error(f"Dataset directory not found at {data_dir}")
        return

    # 1. Load raw relations using Hybrid Approach
    logger.info("Discovering raw relations...")
    raw_list = get_raw_relations(data_dir)
    logger.info(f"Extracted {len(raw_list)} raw relations from DisGeNet.")

    # 2. Refine with LLM
    config = LLMConfig(temperature=0.0)
    refiner = LiteLLMRelationRefiner(config)

    try:
        # Get refined forward relations (n)
        forward_relations = refiner.refine(raw_list)

        # Apply the 2n + 1 schema (n forward, n reverse, 1 self-loop)
        full_schema = refiner.generate_full_schema(forward_relations)

        # 3. Backup original and save final schema to relations.txt
        if not backup_rel_path.exists():
            # If we just scanned, relations.txt might not exist or we should save raw_list
            logger.info(f"Saving raw relations backup to {backup_rel_path}")
            with open(backup_rel_path, "w") as f:
                for rel in raw_list:
                    f.write(f"{rel}\n")

        logger.info(f"Saving final schema ({len(full_schema)} relations) to {final_rel_path}")
        with open(final_rel_path, "w") as f:
            for rel in full_schema:
                f.write(f"{rel}\n")

        logger.success("Disease-Gene relation preprocessing complete.")
        logger.info(f"Schema summary: {len(forward_relations)} Forward, {len(forward_relations)} Reverse, 1 Self-loop.")

    except Exception as e:
        logger.error(f"Refinement failed: {e}")


if __name__ == "__main__":
    relation_preprocess_disgenet()
