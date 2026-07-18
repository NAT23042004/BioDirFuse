from biodirfuse.config.schema import DataloaderConfig

from .base import DataLoader, register_loader


@register_loader("mock")
class MockLoader(DataLoader):
    """
    DataLoader subclass for the mock dataset.
    """

    def __init__(self, config: DataloaderConfig):
        super().__init__(config=config)

    def _get_loader_name(self) -> str:
        return "mock"


@register_loader("disgenet")
class DisGeNetLoader(DataLoader):
    """
    DataLoader subclass for the DisGeNet dataset.
    """

    def __init__(self, config: DataloaderConfig):
        super().__init__(config=config)

    def _get_loader_name(self) -> str:
        return "disgenet"


@register_loader("stitch")
class STITCHLoader(DataLoader):
    """
    DataLoader subclass for the STITCH dataset.
    """

    def __init__(self, config: DataloaderConfig):
        super().__init__(config=config)

    def _get_loader_name(self) -> str:
        return "stitch"


@register_loader("umls")
class UMLSLoader(DataLoader):
    """
    DataLoader subclass for the UMLS dataset.
    """

    def __init__(self, config: DataloaderConfig):
        super().__init__(config=config)

    def _get_loader_name(self) -> str:
        return "umls"


@register_loader("pharmgkb")
class PharmGKBLoader(DataLoader):
    """
    DataLoader subclass for the PharmGKB dataset.
    """

    def __init__(self, config: DataloaderConfig):
        super().__init__(config=config)

    def _get_loader_name(self) -> str:
        return "pharmgkb"
