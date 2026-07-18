import os
from typing import List

import litellm
from dotenv import load_dotenv
from loguru import logger

from biodirfuse.config.schema import LLMConfig
from biodirfuse.preprocess.base import RelationRefiner
from biodirfuse.preprocess.prompt import SYSTEM_PROMPT

load_dotenv()


class LiteLLMRelationRefiner(RelationRefiner):
    """
    Refines and reorders knowledge graph relations using LiteLLM for multi-provider compatibility.
    """

    def __init__(self, config: LLMConfig):
        """
        Initializes the LiteLLMRelationRefiner.

        Args:
            config (LLMConfig): Pydantic configuration object containing model name, temperature, and top_p.
        """
        self.model = os.getenv("MODEL_NAME")
        self.config = config

    def refine(self, relations: List[str], **kwargs) -> List[str]:
        """
        Sends the list of relations to the LLM for refinement.

        Args:
            relations (List[str]): Raw relation list.
            **kwargs: Overrides for litellm.completion.

        Returns:
            List[str]: Refined forward relations.
        """
        user_content = "Raw Relations:\n" + "\n".join(relations)

        logger.info(f"Refining {len(relations)} relations using model {self.model} via LiteLLM...")

        try:
            response = litellm.completion(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                api_key=os.getenv("LLM_API_KEY"),
                **kwargs,
            )

            refined_content = response.choices[0].message.content.strip()
            refined_list = [line.strip() for line in refined_content.split("\n") if line.strip()]

            logger.info(f"Successfully refined {len(relations)} relations into {len(refined_list)} relations.")
            return refined_list

        except Exception as e:
            logger.error(f"LiteLLM refinement failed: {e}")
            raise e

    @staticmethod
    def generate_full_schema(forward_relations: List[str]) -> List[str]:
        """
        Generates the full 2n+1 relation list following the project schema:
        - 0 to n-1: Forward
        - n to 2n-1: Reverse (prefixed with 'rev_')
        - 2n: Self-loop ('self_loop')

        Args:
            forward_relations (List[str]): The n refined forward relations.

        Returns:
            List[str]: The full list of 2n+1 relation names in order.
        """
        reverse_relations = [f"rev_{rel}" for rel in forward_relations]
        self_loop = ["self_loop"]

        return forward_relations + reverse_relations + self_loop
