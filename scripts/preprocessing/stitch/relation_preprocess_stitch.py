from pathlib import Path

from loguru import logger

from biodirfuse.config.schema import LLMConfig
from biodirfuse.preprocess.llm_refiner import LiteLLMRelationRefiner
from biodirfuse.preprocess.utils import get_raw_relations


def relation_preprocess_stitch(data_path: str = "data/Protein-Chemical"):
    data_dir = Path(data_path)
    final_rel_path = data_dir / "relations.txt"
    backup_rel_path = data_dir / "relations_raw.txt"

    # 1. Load raw relations using Hybrid Approach
    logger.info("Discovering raw relations...")
    raw_list = get_raw_relations(data_dir)
    logger.info(f"Extracted {len(raw_list)} raw relations from STITCH.")

    config = LLMConfig(temperature=0.0)
    refiner = LiteLLMRelationRefiner(config)

    try:
        forward_relations = refiner.refine(raw_list)
        full_schema = refiner.generate_full_schema(forward_relations)

        if not backup_rel_path.exists():
            with open(backup_rel_path, "w") as f:
                for rel in raw_list:
                    f.write(f"{rel}\n")

        with open(final_rel_path, "w") as f:
            for rel in full_schema:
                f.write(f"{rel}\n")

        logger.success(f"STITCH schema generated: {len(full_schema)} relations.")
    except Exception as e:
        logger.error(f"Refinement failed: {e}")


if __name__ == "__main__":
    relation_preprocess_stitch()
