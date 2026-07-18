from abc import ABC, abstractmethod
from typing import Any, List


class BasePreprocessor(ABC):
    """
    Abstract base class for all preprocessors in the BioGraphFusion pipeline.
    """

    @abstractmethod
    def preprocess(self, data: Any, **kwargs) -> Any:
        """
        Main preprocessing method.

        Args:
            data: The input data to preprocess.
            **kwargs: Additional configuration or parameters.

        Returns:
            The preprocessed data.
        """
        pass


class RelationRefiner(BasePreprocessor):
    """
    Base class for relation-specific refinement logic.
    """

    @abstractmethod
    def refine(self, relations: List[str], **kwargs) -> List[str]:
        """
        Refines and reorders a list of relations.

        Args:
            relations (List[str]): A list of raw relation names.
            **kwargs: Additional configuration (e.g., model name, temperature).

        Returns:
            List[str]: A list of refined and ordered relation names (Forward set).
        """
        pass

    def preprocess(self, relations: List[str], **kwargs) -> List[str]:
        return self.refine(relations, **kwargs)
