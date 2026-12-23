"""The GKR protocol for layered arithmetic circuits with a linear-time prover."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

from .field import Field, is_power_of_two, log2_exact
from .sumcheck import SumcheckProof, sumcheck_prove, sumcheck_verify
from .transcript import Transcript, VerificationError


class Gate(NamedTuple):
    """A fan-in-two gate reading two wires of the layer below."""

    op: str  # "add" or "mul"
    left: int
    right: int


@dataclass(frozen=True)
class Circuit:
    """Layers are listed from the one above the inputs up to the output."""

    input_size: int
    layers: tuple[tuple[Gate, ...], ...]

    def __post_init__(self) -> None:
        if not is_power_of_two(self.input_size) or not self.layers:
            raise ValueError("need a power-of-two input size and at least one layer")
        width = self.input_size
        for layer in self.layers:
            if not is_power_of_two(len(layer)):
                raise ValueError("layer sizes must be powers of two")
            for gate in layer:
                if gate.op not in ("add", "mul") or not (
                        0 <= gate.left < width and 0 <= gate.right < width):
                    raise ValueError(f"invalid gate {gate}")
            width = len(layer)

    @property
    def size(self) -> int:
        return sum(len(layer) for layer in self.layers)

    def evaluate(self, field: Field, inputs: Sequence[int]) -> list[list[int]]:
        """Wire values of every layer, inputs first."""
        if len(inputs) != self.input_size:
            raise ValueError("wrong number of inputs")
        values = [[v % field.p for v in inputs]]
        for layer in self.layers:
            below = values[-1]
            values.append([
                (below[g.left] + below[g.right] if g.op == "add"
                 else below[g.left] * below[g.right]) % field.p
                for g in layer
            ])
        return values


def matmul_circuit(n: int) -> Circuit:
    """Circuit computing ``AB`` from the row-major concatenation of A and B."""
    log2_exact(n)
    products = tuple(
        Gate("mul", i * n + k, n * n + k * n + j)
        for i in range(n) for j in range(n) for k in range(n))
    layers = [products]
    width = n**3
    while width > n * n:
        layers.append(tuple(Gate("add", 2 * i, 2 * i + 1) for i in range(width // 2)))
        width //= 2
    return Circuit(2 * n * n, tuple(layers))


def sum_of_powers_circuit(width: int, squarings: int) -> Circuit:
    """Compute ``sum_i x_i^(2^squarings)`` over ``width`` inputs."""
    inputs = width
    layers = [tuple(Gate("mul", i, i) for i in range(width))
              for _ in range(squarings)]
    while width > 1:
        layers.append(tuple(Gate("add", 2 * i, 2 * i + 1) for i in range(width // 2)))
        width //= 2
    return Circuit(inputs, tuple(layers))


@dataclass
class LayerProof:
    """Two sum-check phases and the claimed values ``W(u)`` and ``W(v)``."""

    left_phase: SumcheckProof
    right_phase: SumcheckProof
    value_left: int
    value_right: int


@dataclass
class GKRProof:
    layers: list[LayerProof]

    def size_in_elements(self) -> int:
        return sum(lp.left_phase.size_in_elements()
                   + lp.right_phase.size_in_elements() + 2 for lp in self.layers)


def _start(field: Field, circuit: Circuit, inputs: Sequence[int],
           outputs: Sequence[int]) -> tuple[Transcript, list[int]]:
    """Bind the whole statement and draw the random output-layer point."""
    transcript = Transcript("gkr")
    transcript.absorb_ints("header", [field.p, circuit.input_size])
    for layer in circuit.layers:
        transcript.absorb_ints("layer", [
            x for g in layer for x in (int(g.op == "mul"), g.left, g.right)])
    transcript.absorb_ints("inputs", [v % field.p for v in inputs])
    transcript.absorb_ints("outputs", list(outputs))
    point = [transcript.challenge(field.p)
             for _ in range(log2_exact(len(circuit.layers[-1])))]
    return transcript, point


_PRODUCT_PLUS_LINEAR = [(1, (0, 1)), (1, (2,))]  # W * H1 + H2


def gkr_prove(field: Field, circuit: Circuit,
              inputs: Sequence[int]) -> tuple[list[int], GKRProof]:
    """Evaluate the circuit and prove the outputs (Libra's two-phase prover)."""
    p = field.p
    values = circuit.evaluate(field, inputs)
    outputs = values[-1]
    transcript, point = _start(field, circuit, inputs, outputs)
    weights = field.eq_table(point)  # coefficient of each gate in the claim
    proofs = []
    for depth in range(len(circuit.layers) - 1, -1, -1):
        gates, below = circuit.layers[depth], values[depth]
        h1, h2 = [0] * len(below), [0] * len(below)
        for weight, g in zip(weights, gates):
            if g.op == "mul":
                h1[g.left] += weight * below[g.right]
            else:
                h1[g.left] += weight
                h2[g.left] += weight * below[g.right]
        left_phase, u, finals = sumcheck_prove(
            field, [below, [x % p for x in h1], [x % p for x in h2]],
            _PRODUCT_PLUS_LINEAR, transcript)
        w_u = finals[0]
        eq_u = field.eq_table(u)
        g1, g2 = [0] * len(below), [0] * len(below)
        for weight, g in zip(weights, gates):
            combined = weight * eq_u[g.left]
            if g.op == "mul":
                g1[g.right] += combined * w_u
            else:
                g1[g.right] += combined
                g2[g.right] += combined * w_u
        right_phase, v, finals = sumcheck_prove(
            field, [below, [x % p for x in g1], [x % p for x in g2]],
            _PRODUCT_PLUS_LINEAR, transcript)
        w_v = finals[0]
        proofs.append(LayerProof(left_phase, right_phase, w_u, w_v))
        transcript.absorb_ints("claims", [w_u, w_v])
        alpha, beta = transcript.challenge(p), transcript.challenge(p)
        weights = [(alpha * a + beta * b) % p
                   for a, b in zip(eq_u, field.eq_table(v))]
    return outputs, GKRProof(proofs)


def gkr_verify(field: Field, circuit: Circuit, inputs: Sequence[int],
               outputs: Sequence[int], proof: GKRProof) -> None:
    """Accept or raise, without ever computing the intermediate wire values."""
    p = field.p
    if len(outputs) != len(circuit.layers[-1]) or len(inputs) != circuit.input_size:
        raise VerificationError("statement has the wrong shape")
    if len(proof.layers) != len(circuit.layers):
        raise VerificationError("wrong number of layer proofs")
    if any(not 0 <= y < p for y in outputs):
        raise VerificationError("non-canonical output")
    transcript, point = _start(field, circuit, inputs, outputs)
    claim = field.mle_eval(outputs, point)
    weights = field.eq_table(point)
    for depth, layer_proof in zip(range(len(circuit.layers) - 1, -1, -1), proof.layers):
        gates = circuit.layers[depth]
        width = len(circuit.layers[depth - 1]) if depth else circuit.input_size
        k = log2_exact(width)
        u, after_left = sumcheck_verify(
            field, claim, layer_proof.left_phase, k, 2, transcript)
        # The second phase starts from the value the first one ended on.
        v, final = sumcheck_verify(
            field, after_left, layer_proof.right_phase, k, 2, transcript)
        w_u, w_v = layer_proof.value_left, layer_proof.value_right
        if not (0 <= w_u < p and 0 <= w_v < p):
            raise VerificationError("non-canonical wire claim")
        eq_u, eq_v = field.eq_table(u), field.eq_table(v)
        add_eval = mul_eval = 0
        for weight, g in zip(weights, gates):
            term = weight * eq_u[g.left] % p * eq_v[g.right]
            if g.op == "mul":
                mul_eval += term
            else:
                add_eval += term
        if (add_eval * (w_u + w_v) + mul_eval * w_u * w_v) % p != final:
            raise VerificationError(f"gate check failed at layer {depth}")
        transcript.absorb_ints("claims", [w_u, w_v])
        alpha, beta = transcript.challenge(p), transcript.challenge(p)
        claim = (alpha * w_u + beta * w_v) % p
        weights = [(alpha * a + beta * b) % p for a, b in zip(eq_u, eq_v)]
    # At the input layer the verifier checks the combined claim itself.
    padded = [x % p for x in inputs]
    if sum(w * x for w, x in zip(weights, padded)) % p != claim:
        raise VerificationError("input layer check failed")
