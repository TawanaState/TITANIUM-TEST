from dataclasses import dataclass

@dataclass(frozen=True)
class TitaniumBaseConfig:
    d_model: int = 1536
    num_heads: int = 16
    hidden_dim: int = 4096
    chunk_size: int = 128
    top_k: int = 8

@dataclass(frozen=True)
class TitaniumCpuPoCConfig:
    d_model: int = 128
    num_heads: int = 2
    hidden_dim: int = 256
    chunk_size: int = 32
    top_k: int = 4
