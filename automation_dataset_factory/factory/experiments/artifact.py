import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
from uuid import uuid4


class ArtifactType(str, Enum):
    """Enum categorizing experiment artifact types.

    Attributes:
        CHECKPOINT: Full model checkpoint.
        LORA_ADAPTER: LoRA adapter weights.
        MERGED_MODEL: Merged base + adapter model.
        GGUF: GGUF quantized format.
        QUANTIZED: Other quantized format.
        TOKENIZER: Tokenizer files.
        CONFIG: Configuration files.
        METRICS: Metrics output files.
        EVALUATION: Evaluation results.
        BENCHMARK: Benchmark results.
        MODEL_CARD: Model card documentation.
        LOG: Log files.
        OTHER: Uncategorized artifact type.
    """

    CHECKPOINT = "checkpoint"
    LORA_ADAPTER = "lora_adapter"
    MERGED_MODEL = "merged_model"
    GGUF = "gguf"
    QUANTIZED = "quantized"
    TOKENIZER = "tokenizer"
    CONFIG = "config"
    METRICS = "metrics"
    EVALUATION = "evaluation"
    BENCHMARK = "benchmark"
    MODEL_CARD = "model_card"
    LOG = "log"
    OTHER = "other"


@dataclass
class ExperimentArtifact:
    """Represents a file artifact produced during an experiment run.

    Stores metadata including path, type, size, SHA-256 hash,
    and creation timestamp.

    Attributes:
        id: Unique artifact identifier (UUID).
        run_id: Foreign key to the parent run.
        path: Absolute filesystem path to the artifact.
        type: ArtifactType categorization.
        size_bytes: File size in bytes.
        hash: SHA-256 hex digest of the file.
        created_at: ISO 8601 timestamp of creation.
        metadata: Arbitrary key-value metadata.
    """

    id: str = ""
    run_id: str = ""
    path: str = ""
    type: ArtifactType = ArtifactType.OTHER
    size_bytes: int = 0
    hash: str = ""
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, run_id: str, path: str, artifact_type: ArtifactType = ArtifactType.OTHER, metadata: Optional[Dict[str, Any]] = None) -> "ExperimentArtifact":
        """Create a new artifact by inspecting the file on disk.

        Computes the absolute path, file size, and SHA-256 hash.

        Args:
            run_id: The parent run ID.
            path: Filesystem path to the artifact file.
            artifact_type: Categorization of the artifact.
            metadata: Optional key-value metadata.

        Returns:
            A new ExperimentArtifact instance.
        """
        abs_path = os.path.abspath(path)
        size = os.path.getsize(abs_path) if os.path.exists(abs_path) else 0
        file_hash = cls._compute_hash(abs_path) if os.path.exists(abs_path) and os.path.isfile(abs_path) else ""
        return cls(
            id=str(uuid4()),
            run_id=run_id,
            path=abs_path,
            type=artifact_type,
            size_bytes=size,
            hash=file_hash,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )

    @staticmethod
    def _compute_hash(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the artifact to a dictionary.

        Returns:
            Dictionary representation of the artifact.
        """
        return {
            "id": self.id,
            "run_id": self.run_id,
            "path": self.path,
            "type": self.type.value if isinstance(self.type, ArtifactType) else self.type,
            "size_bytes": self.size_bytes,
            "hash": self.hash,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentArtifact":
        """Create an ExperimentArtifact from a dictionary.

        Args:
            d: Dictionary containing artifact fields.

        Returns:
            A new ExperimentArtifact instance.
        """
        type_str = d.get("type", "other")
        atype = ArtifactType(type_str) if isinstance(type_str, str) and type_str in ArtifactType._value2member_map_ else ArtifactType.OTHER
        return cls(
            id=d.get("id", ""),
            run_id=d.get("run_id", ""),
            path=d.get("path", ""),
            type=atype or ArtifactType.OTHER,
            size_bytes=d.get("size_bytes", 0),
            hash=d.get("hash", ""),
            created_at=d.get("created_at", ""),
            metadata=d.get("metadata", {}),
        )
