"""Units of Qwen2.5-0.5B and the bit-width chosen for each one."""

from dataclasses import dataclass
from typing import Literal, Mapping

DECODER_BITS = (1, 2, 4, 8, 16)
EMBEDDING_BITS = (4, 8, 16)
GROUP_SIZE = 128

UnitKind = Literal["decoder", "embedding"]
PROJECTION_ORDER = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


@dataclass(frozen=True)
class Unit:
    """One weight matrix that receives a single bit-width."""

    name: str
    kind: UnitKind
    out_features: int
    in_features: int

    @property
    def n_weights(self) -> int:
        return self.out_features * self.in_features

    def allowed_bits(self) -> tuple[int, ...]:
        if self.kind == "embedding":
            return EMBEDDING_BITS
        if self.kind == "decoder":
            return DECODER_BITS
        raise ValueError(f"unknown unit kind {self.kind}")


@dataclass(frozen=True)
class FixedTensor:
    """A norm or bias stored at the checkpoint dtype. It is not a Unit."""

    name: str
    numel: int


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    hidden: int
    intermediate: int
    vocab: int
    kv_out: int

    def units(self) -> tuple[Unit, ...]:
        embedding = Unit(
            name="model.embed_tokens.weight",
            kind="embedding",
            out_features=self.vocab,
            in_features=self.hidden,
        )
        decoder: list[Unit] = []
        for layer in range(self.n_layers):
            for projection in PROJECTION_ORDER:
                out_features, in_features = self._shape(projection)
                decoder.append(
                    Unit(
                        name=f"model.layers.{layer}.{projection}.weight",
                        kind="decoder",
                        out_features=out_features,
                        in_features=in_features,
                    )
                )
        return (embedding, *decoder)

    def fixed_tensors(self) -> tuple[FixedTensor, ...]:
        tensors: list[FixedTensor] = []
        for layer in range(self.n_layers):
            prefix = f"model.layers.{layer}"
            tensors.append(FixedTensor(f"{prefix}.self_attn.q_proj.bias", self.hidden))
            tensors.append(FixedTensor(f"{prefix}.self_attn.k_proj.bias", self.kv_out))
            tensors.append(FixedTensor(f"{prefix}.self_attn.v_proj.bias", self.kv_out))
            tensors.append(FixedTensor(f"{prefix}.input_layernorm.weight", self.hidden))
            tensors.append(
                FixedTensor(f"{prefix}.post_attention_layernorm.weight", self.hidden)
            )
        tensors.append(FixedTensor("model.norm.weight", self.hidden))
        return tuple(tensors)

    def _shape(self, projection: str) -> tuple[int, int]:
        if projection == "self_attn.q_proj":
            return self.hidden, self.hidden
        if projection == "self_attn.k_proj":
            return self.kv_out, self.hidden
        if projection == "self_attn.v_proj":
            return self.kv_out, self.hidden
        if projection == "self_attn.o_proj":
            return self.hidden, self.hidden
        if projection == "mlp.gate_proj":
            return self.intermediate, self.hidden
        if projection == "mlp.up_proj":
            return self.intermediate, self.hidden
        if projection == "mlp.down_proj":
            return self.hidden, self.intermediate
        raise ValueError(f"unknown projection {projection}")


QWEN_0_5B = ModelSpec(
    name="Qwen/Qwen2.5-0.5B-Instruct",
    n_layers=24,
    hidden=896,
    intermediate=4864,
    vocab=151936,
    kv_out=128,
)


@dataclass(frozen=True)
class Allocation:
    """One bit-width for every Unit."""

    bits: Mapping[str, int]

    def bit_width(self, unit: Unit) -> int:
        try:
            bits = self.bits[unit.name]
        except KeyError as exc:
            raise KeyError(f"allocation is missing {unit.name}") from exc
        if bits not in unit.allowed_bits():
            allowed = ", ".join(str(item) for item in unit.allowed_bits())
            raise ValueError(f"{unit.name} cannot be {bits}-bit; allowed: {allowed}")
        return bits


def uniform_allocation(spec: ModelSpec, decoder_bits: int, embedding_bits: int) -> Allocation:
    bits: dict[str, int] = {}
    for unit in spec.units():
        choice = embedding_bits if unit.kind == "embedding" else decoder_bits
        if choice not in unit.allowed_bits():
            raise ValueError(f"{unit.kind} cannot be {choice}-bit")
        bits[unit.name] = choice
    return Allocation(bits)
