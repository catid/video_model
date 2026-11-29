"""second_opt: Accelerated second-order optimizers and 8-GPU LLM benchmark harness."""

from second_opt.data import (
    HEADER_BYTES,
    HEADER_MAGIC,
    HEADER_VERSION,
    DistributedTokenLoader,
    FixedValidationLoader,
    TokenShardStream,
    verify_shard,
)
from second_opt.distributed import (
    CudaStepTimer,
    DistContext,
    RunningStats,
    ShardingPlan,
    broadcast_model_state,
    build_sharding_plan,
    cleanup_distributed,
    setup_distributed,
)
from second_opt.model import (
    LlamaLM,
    MatrixParamSpec,
    ModelConfig,
    ParameterPartition,
    partition_parameters,
)

__all__ = [
    "CudaStepTimer",
    "DistContext",
    "DistributedTokenLoader",
    "FixedValidationLoader",
    "HEADER_BYTES",
    "HEADER_MAGIC",
    "HEADER_VERSION",
    "LlamaLM",
    "MatrixParamSpec",
    "ModelConfig",
    "ParameterPartition",
    "RunningStats",
    "ShardingPlan",
    "TokenShardStream",
    "broadcast_model_state",
    "build_sharding_plan",
    "cleanup_distributed",
    "partition_parameters",
    "setup_distributed",
    "verify_shard",
]
