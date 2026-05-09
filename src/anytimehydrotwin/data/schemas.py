from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SequenceBatch:
    features: object
    targets: object


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    feature_columns: Sequence[str]
    target_column: str
