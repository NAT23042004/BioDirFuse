from typing import List, Literal

from pydantic import BaseModel, ConfigDict


class DataloaderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    data_path: str
    max_BKG_triples: int = -1
    fact_ratio: float = 0.96
    enable_remove_1hop_edges: bool = False
    training_protocol: Literal["forward", "bidirectional"] = "forward"
    evaluation_protocol: Literal["forward", "bidirectional"] = "forward"
    BKG_list: List[str] | None = None


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hidden_dimension: int = 128
    attention_dimension: int = 128
    relation_embedding_dimension: int = 128
    number_of_layers: int = 2
    number_of_nodes_topk: int = 20
    number_of_edges_topk: int = 20
    tau: float = 0.5
    dropout: float = 0.1
    activation_function: str = "relu"
    gate: str = "LSTM"
    Lambda: float = 1e-3
    use_gated_fusion: bool = True
    refinement_cell: Literal["LSTMCell", "GRUCell", "RNNCell"] = "LSTMCell"
    use_dqap: bool = True
    use_n3_regularization: bool = True
    regularization_weight: float = 1e-3
    initial_size: float = 1e-3


class TrainerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_rate: float = 1e-3
    decay_rate: float = 0.999
    weight_decay: float = 1e-5
    batch_size: int = 32
    eval_batch_size: int = 32
    optimizer: Literal["Adam", "Adagrad"] = "Adam"
    scheduler: Literal["exp"] = "exp"
    use_amp: bool = True
    save_dir: str = "results"
    device: Literal["cuda", "cpu"] = "cuda"
    min_val_mrr: float = 0.1
    num_epochs: int = 100
    eval_interval: int = 1
    seed: int = 2304


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_loader: DataloaderConfig
    model: ModelConfig
    trainer: TrainerConfig
    preprocess: "PreprocessConfig | None" = None


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.7
    top_p: float = 0.9


class PreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm: LLMConfig
