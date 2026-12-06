"""Alternative import path for the Qdrant generation-rebuild API.

The implementation lives in :mod:`docsgpt.vectorstore.qdrant_generation`
(singular); this module re-exports its public surface so callers and tests
can import the feature under the plural module name as well.
"""

from docsgpt.vectorstore.qdrant_generation import (
    GenerationBusy,
    GenerationCancelled,
    GenerationState,
    InMemoryGenerationStateStore,
    PromotionResult,
    BuildHandle,
    QdrantGenerationManager,
    QdrantGenerationRebuilder,
    QdrantGenerationStateStore,
    SourceDeleteResult,
    generation_collection_name,
    is_source_generation_collection,
    parse_generation_collection,
    rebuild_qdrant_source,
    rebuild_source_generation,
    source_operation,
    source_operation_lock,
    source_slug,
    staging_owner,
    state_collection_name,
    state_point_id,
)

__all__ = [
    "GenerationBusy",
    "GenerationCancelled",
    "GenerationState",
    "InMemoryGenerationStateStore",
    "PromotionResult",
    "BuildHandle",
    "QdrantGenerationManager",
    "QdrantGenerationRebuilder",
    "QdrantGenerationStateStore",
    "SourceDeleteResult",
    "generation_collection_name",
    "is_source_generation_collection",
    "parse_generation_collection",
    "rebuild_qdrant_source",
    "rebuild_source_generation",
    "source_operation",
    "source_operation_lock",
    "source_slug",
    "staging_owner",
    "state_collection_name",
    "state_point_id",
]
