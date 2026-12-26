"""Matrix products with weights stored as interleaved 32-row tiles.

The kernel sources are ``kernels/tiled_matmul.metal`` and
``kernels/block_rotation.metal``.

A tile holds 32 rows whose code bytes are interleaved, so one SIMD group reads
a whole tile with one row per lane and no gather. A tile stores either indices
into fixed Gaussian Lloyd-Max levels (3 to 5 bits per weight) or tail-biting
trellis streams that spend 4 to 8 bits on four weights. The kernels decode 64
columns at a time while they multiply; weights are never expanded.

Steps of at most eight tokens run the same per-row arithmetic for every token
count, so their results do not depend on how tokens are grouped into steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mlx.core as mx

from .metal_source import metal_header
from .packed_matmul import ExpertPlan

LEVELS3, LEVELS4, LEVELS5 = range(3)
TRELLIS_BITS = (4, 5, 6, 7, 8)
"""Bits per symbol of four weights; a trellis format's id is its bit count."""

TILE_ROWS = 32
MAX_ROW_TOKENS = 8
"""Most tokens of a step whose results do not depend on the token count."""

STREAM_COLUMNS = 576
"""Columns covered by one tail-biting trellis stream."""

_LEVEL_BITS = {LEVELS3: 3, LEVELS4: 4, LEVELS5: 5}
_LEVEL_GROUP = {LEVELS3: 128, LEVELS4: 128, LEVELS5: 64}
_CODE_ALIGNMENT = 64
_BLOCKED_TOKENS = 32
_DUAL_TOKENS = 64
_DUAL_THREADS = 64
_PRODUCT_ROWS = 4
_ROTATION_SIMDGROUPS = 3
_ROTATION_THREADS = _ROTATION_SIMDGROUPS * 32
_PLAIN, _SIGMOID, _SOFT = range(3)
_TRELLIS_MASK = sum(1 << bits for bits in TRELLIS_BITS)

_DENSE_SOURCE = """
    threadgroup half4 staged[MAX_TOKENS > 8 ? 512 : 1];
    mlx_air::tiled_dense<FORMATS, N, MAX_TOKENS>(
        reinterpret_cast<const device uchar*>(codes), scales, descriptors,
        mlx_air::tiled_step_book<MAX_TOKENS>(
            reinterpret_cast<const device half4*>(book)), x, meta, y,
        reinterpret_cast<threadgroup half*>(staged), EXTRA,
        threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
        thread_index_in_simdgroup);
"""

_DENSE_DUAL_SOURCE = """
    threadgroup half4 staged0[512];
    threadgroup half4 staged1[512];
    mlx_air::tiled_dense_dual<FORMATS, N>(
        reinterpret_cast<const device uchar*>(codes), scales, descriptors,
        mlx_air::TiledTurnedBook{reinterpret_cast<const device half4*>(book)},
        x, meta, y, reinterpret_cast<threadgroup half*>(staged0),
        reinterpret_cast<threadgroup half*>(staged1), EXTRA,
        threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_EXPERT_SOURCE = """
    threadgroup half4 staged[MAX_TOKENS > 8 ? 512 : 1];
    mlx_air::tiled_expert<FORMATS, N, MAX_TOKENS, SIDE>(
        reinterpret_cast<const device uchar*>(codes), scales, layout,
        mlx_air::tiled_step_book<MAX_TOKENS>(
            reinterpret_cast<const device half4*>(book)), x, experts, order, units,
        units_shape[0], meta, y, reinterpret_cast<threadgroup half*>(staged),
        threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
        thread_index_in_simdgroup);
"""

_EXPERT_DUAL_SOURCE = """
    threadgroup half4 staged0[512];
    threadgroup half4 staged1[512];
    mlx_air::tiled_expert_dual<FORMATS, N, SIDE>(
        reinterpret_cast<const device uchar*>(codes), scales, layout,
        mlx_air::TiledTurnedBook{reinterpret_cast<const device half4*>(book)},
        x, experts, order, units, units_shape[0], meta, y,
        reinterpret_cast<threadgroup half*>(staged0),
        reinterpret_cast<threadgroup half*>(staged1),
        threadgroup_position_in_grid.x, threadgroup_position_in_grid.y,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_PLAIN_EXTRA = "mlx_air::TiledPlain{}"
_CORRECTION_EXTRA = """mlx_air::TiledCorrection<U>{
            up, low, uint(up_shape[1]), uint(up_shape[0]), meta[1]}"""

_INPUT_PRODUCTS_SOURCE = """
    uint token = threadgroup_position_in_grid.y;
    mlx_air::RotationSource<INPUT, N, X> source{
        x + ulong(token) * N,
        gate + ulong(token) * gate_layout[0] + gate_layout[1], x, float2(1.0f)};
    mlx_air::rotation_input_products<N, GROUP>(
        source, weight, y + token * weight_shape[0],
        threadgroup_position_in_grid.x * GROUP, weight_shape[0],
        thread_index_in_simdgroup);
"""

_GATE_SOURCE = """
    uint2 at = thread_position_in_grid.xy;
    mlx_air::RotationSource<INPUT, N, X> source{
        x + ulong(at.y) * N, gate + ulong(at.y) * gate_layout[0] + gate_layout[1],
        x, float2(1.0f)};
    y[ulong(at.y) * N + at.x] = source.raw(at.x);
"""

_ROTATE_SOURCE = """
    constexpr uint WIDTH = A * B;
    uint tokens = x_shape[1];
    uint index = threadgroup_position_in_grid.x;
    uint row = (index / tokens) * tokens + index % tokens;
    threadgroup float staged[INPUT == mlx_air::ROTATE_PLAIN ? 1 : WIDTH];
    mlx_air::RotationSource<INPUT, WIDTH, X> source{
        x + ulong(row) * (INPUT == mlx_air::ROTATE_SOFT ? 2 * WIDTH : WIDTH),
        gate + ulong(index % tokens) * gate_layout[0] + gate_layout[1],
        signs, float2(caps[0], caps[1])};
    mlx_air::rotate_blocks<INPUT, A, B, SIMDGROUPS>(
        source, factor, y + ulong(index) * WIDTH, staged,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""


@dataclass(frozen=True)
class TiledMatrix:
    """One tiled matrix of a dense bank.

    Attributes:
        fmt: ``LEVELS*`` or a member of :data:`TRELLIS_BITS`.
        rows: Rows, a multiple of 32.
        codes: ``uint8`` codes.
        scales: Float16 scales: per tile, column group and row for level
            formats, per row for trellis formats.
        input_index: Input the matrix multiplies.
    """

    fmt: int
    rows: int
    codes: mx.array
    scales: mx.array
    input_index: int = 0


def tile_bytes(fmt: int, input_width: int) -> int:
    """Return the code bytes of one tile."""

    if fmt in TRELLIS_BITS:
        return input_width * fmt
    return input_width * _LEVEL_BITS[fmt] * TILE_ROWS // 8


def _scales_per_tile(fmt: int, input_width: int) -> int:
    if fmt in TRELLIS_BITS:
        return TILE_ROWS
    return input_width // _LEVEL_GROUP[fmt] * TILE_ROWS


def _check_width(fmt: int, input_width: int) -> None:
    unit = STREAM_COLUMNS if fmt in TRELLIS_BITS else 128
    if input_width <= 0 or input_width % unit:
        raise ValueError(f"tiled width {input_width} must be a multiple of {unit}")


def expand_book(book: mx.array) -> mx.array:
    """Return the kernels' trellis table for a stored codebook.

    Args:
        book: ``(1024, 4)`` int8 codebook.

    Returns:
        ``(5120, 4)`` float16 table: the codebook, which short steps read, then
        4096 rows where row ``4 * i + r`` is row ``i`` rotated left by ``r``
        columns, which longer steps read.
    """

    rows = book.astype(mx.float16)
    turned = mx.stack([mx.roll(rows, -turn, axis=1) for turn in range(4)], axis=1)
    return mx.contiguous(mx.concatenate([rows, turned.reshape(-1, 4)]))


def _row_tokens(tokens: int) -> int:
    return 1 << (tokens - 1).bit_length()


class TiledBank:
    """Tiled matrices that share an input width, multiplied in one launch."""

    def __init__(
        self,
        input_width: int,
        matrices: Sequence[TiledMatrix],
        book: mx.array,
    ):
        """Assemble the bank; output columns follow the order of ``matrices``.

        Args:
            input_width: Columns of every matrix.
            matrices: Matrices to concatenate.
            book: Trellis table from :func:`expand_book`.

        Raises:
            ValueError: If a matrix does not hold whole tiles.
        """

        self.input_width = input_width
        self.book = book
        self.formats = 0
        self.output_rows = 0
        codes: list[mx.array] = []
        scales: list[mx.array] = []
        descriptors: list[tuple[int, ...]] = []
        code_offset = scale_offset = 0
        for matrix in matrices:
            _check_width(matrix.fmt, input_width)
            size = tile_bytes(matrix.fmt, input_width)
            scale_size = _scales_per_tile(matrix.fmt, input_width)
            tiles = matrix.rows // TILE_ROWS
            if (
                matrix.rows % TILE_ROWS
                or matrix.codes.size != tiles * size
                or matrix.scales.size != tiles * scale_size
            ):
                raise ValueError(
                    f"tiled matrix of {matrix.rows} rows by {input_width} columns "
                    "does not hold whole tiles"
                )
            descriptors += [
                (
                    matrix.fmt,
                    (code_offset + tile * size) // _CODE_ALIGNMENT,
                    scale_offset + tile * scale_size,
                    self.output_rows + tile * TILE_ROWS,
                    matrix.input_index,
                )
                for tile in range(tiles)
            ]
            codes.append(matrix.codes.reshape(-1))
            scales.append(matrix.scales.reshape(-1))
            code_offset += tiles * size
            scale_offset += tiles * scale_size
            self.output_rows += matrix.rows
            self.formats |= 1 << matrix.fmt
        self.tiles = len(descriptors)
        self.codes = mx.concatenate(codes)
        self.scales = mx.concatenate(scales)
        self.descriptors = mx.array(descriptors, dtype=mx.uint32).reshape(-1)

    def first_matrix(self, matrix: TiledMatrix) -> TiledBank:
        """Return a bank of only ``matrix``, sharing this bank's arrays.

        Args:
            matrix: The first matrix this bank was built from.
        """

        first = copy(self)
        first.formats = 1 << matrix.fmt
        first.output_rows = matrix.rows
        first.tiles = matrix.rows // TILE_ROWS
        fields = int(self.descriptors.size) // self.tiles
        first.descriptors = self.descriptors[: first.tiles * fields]
        return first

    def arrays(self) -> list[mx.array]:
        """Return the arrays the bank keeps alive."""

        return [self.codes, self.scales, self.descriptors, self.book]

    def __call__(
        self, x: mx.array, correction: tuple[mx.array, mx.array] | None = None
    ) -> mx.array:
        """Multiply every matrix with its input.

        Args:
            x: ``(inputs, tokens, input_width)`` float16 rotated inputs.
            correction: ``(rows, rank)`` matrix and ``(tokens, rank)`` float32
                vectors whose product is added to the first ``rows`` columns;
                the rank must be a multiple of 32.

        Returns:
            ``(tokens, output_rows)`` float32 products.
        """

        tokens = int(x.shape[1])
        if correction is not None and int(correction[0].shape[1]) % TILE_ROWS:
            raise ValueError(f"correction rank must be a multiple of {TILE_ROWS}")
        can_dual = (
            tokens > _BLOCKED_TOKENS
            and self.tiles >= 128
            and self.input_width % 128 == 0
            and (
                not (self.formats & _TRELLIS_MASK)
                or self.input_width % (2 * STREAM_COLUMNS) == 0
            )
        )
        fused = correction is not None
        if can_dual:
            units = math.ceil(tokens / _DUAL_TOKENS)
            inputs = [
                self.codes,
                self.scales,
                self.descriptors,
                self.book,
                x,
                _meta(tokens, self.output_rows, self.tiles),
            ]
            template: list[tuple[str, Any]] = [
                ("FORMATS", self.formats),
                ("N", self.input_width),
            ]
            if fused:
                assert correction is not None
                inputs += correction
                template.append(("U", correction[0].dtype))
            return _dense_dual_kernel(fused)(
                inputs=inputs,
                template=template,
                grid=(units * _DUAL_THREADS, self.tiles, 1),
                threadgroup=(_DUAL_THREADS, 1, 1),
                output_shapes=[(tokens, self.output_rows)],
                output_dtypes=[mx.float32],
            )[0]
        max_tokens = _BLOCKED_TOKENS if tokens > MAX_ROW_TOKENS else _row_tokens(tokens)
        units = math.ceil(tokens / max_tokens)
        inputs = [
            self.codes,
            self.scales,
            self.descriptors,
            self.book,
            x,
            _meta(tokens, self.output_rows, self.tiles),
        ]
        template = [
            ("FORMATS", self.formats),
            ("N", self.input_width),
            ("MAX_TOKENS", max_tokens),
        ]
        if fused:
            assert correction is not None
            inputs += correction
            template.append(("U", correction[0].dtype))
        return _dense_kernel(fused)(
            inputs=inputs,
            template=template,
            grid=(units * TILE_ROWS, self.tiles, 1),
            threadgroup=(TILE_ROWS, 1, 1),
            output_shapes=[(tokens, self.output_rows)],
            output_dtypes=[mx.float32],
        )[0]


class TiledExperts:
    """One trellis-coded matrix per expert, each with its own bit count."""

    def __init__(
        self,
        input_width: int,
        rows: int,
        codes: mx.array,
        scales: mx.array,
        layout: mx.array,
        side: int,
        book: mx.array,
    ):
        """Validate one side of a layer's experts.

        Args:
            input_width: Columns of every expert matrix.
            rows: Rows of every expert matrix.
            codes: ``uint8`` codes of all experts.
            scales: ``(experts, rows)`` float16 scales.
            layout: ``(experts, 4)`` uint32 bits of both sides, then byte
                offsets of both sides.
            side: Side of ``layout`` this matrix belongs to.
            book: Trellis table from :func:`expand_book`.

        Raises:
            ValueError: If the layout names bytes outside ``codes`` or an
                unknown bit count.
        """

        _check_width(TRELLIS_BITS[0], input_width)
        experts = int(layout.shape[0])
        if rows % TILE_ROWS or tuple(scales.shape) != (experts, rows):
            raise ValueError("expert scales do not match the experts")
        self.formats = 0
        for record in layout.tolist():
            bits, offset = record[side], record[2 + side]
            if bits not in TRELLIS_BITS:
                raise ValueError(f"unknown expert bit count {bits}")
            end = offset + rows // TILE_ROWS * tile_bytes(bits, input_width)
            if end > codes.size or offset % 16:
                raise ValueError("expert codes lie outside the payload")
            self.formats |= 1 << bits
        self.input_width = input_width
        self.output_rows = rows
        self.codes = codes
        self.scales = scales
        self.layout = layout
        self.side = side
        self.book = book
        self.block_tokens = (
            _DUAL_TOKENS if input_width % (2 * STREAM_COLUMNS) == 0 else _BLOCKED_TOKENS
        )

    def arrays(self) -> list[mx.array]:
        """Return the arrays the experts keep alive."""

        return [self.codes, self.scales, self.layout, self.book]

    def __call__(
        self, x: mx.array, experts: mx.array, plan: ExpertPlan, *, x_div: int
    ) -> mx.array:
        """Multiply each slot's input with that slot's expert.

        Args:
            x: ``(slots / x_div, input_width)`` float16 rotated inputs.
            experts: ``(slots,)`` uint32 expert per slot.
            plan: Grouping of ``experts``.
            x_div: Consecutive slots that share one input row.

        Returns:
            ``(slots, output_rows)`` float32 products.
        """

        slots = int(experts.shape[0])
        if (
            plan.max_tokens == _DUAL_TOKENS
            and self.input_width % (2 * STREAM_COLUMNS) == 0
        ):
            return _expert_dual_kernel()(
                inputs=[
                    self.codes,
                    self.scales,
                    self.layout,
                    self.book,
                    x,
                    experts,
                    plan.order,
                    plan.units,
                    _meta(slots, self.output_rows, x_div),
                ],
                template=[
                    ("FORMATS", self.formats),
                    ("N", self.input_width),
                    ("SIDE", self.side),
                ],
                grid=(
                    plan.unit_count * _DUAL_THREADS,
                    self.output_rows // TILE_ROWS,
                    1,
                ),
                threadgroup=(_DUAL_THREADS, 1, 1),
                output_shapes=[(slots, self.output_rows)],
                output_dtypes=[mx.float32],
            )[0]
        return _expert_kernel()(
            inputs=[
                self.codes,
                self.scales,
                self.layout,
                self.book,
                x,
                experts,
                plan.order,
                plan.units,
                _meta(slots, self.output_rows, x_div),
            ],
            template=[
                ("FORMATS", self.formats),
                ("N", self.input_width),
                ("MAX_TOKENS", plan.max_tokens),
                ("SIDE", self.side),
            ],
            grid=(
                plan.unit_count * TILE_ROWS,
                self.output_rows // TILE_ROWS,
                1,
            ),
            threadgroup=(TILE_ROWS, 1, 1),
            output_shapes=[(slots, self.output_rows)],
            output_dtypes=[mx.float32],
        )[0]


def gate_inputs(x: mx.array, gate: tuple[mx.array, int]) -> mx.array:
    """Scale ``(tokens, width)`` float32 inputs by a gate as the rotation does.

    Args:
        x: ``(tokens, width)`` float32 inputs.
        gate: Gate as in :meth:`BlockRotation.__call__`.

    Returns:
        ``(tokens, width)`` float32 gated inputs.
    """

    tokens, width = (int(size) for size in x.shape)
    gates, start = gate
    return _gate_kernel()(
        inputs=[x, gates, _meta(int(gates.shape[1]), start)],
        template=[("INPUT", _SIGMOID), ("N", width), ("X", x.dtype)],
        grid=(width, tokens, 1),
        threadgroup=(min(width, 256), 1, 1),
        output_shapes=[(tokens, width)],
        output_dtypes=[mx.float32],
    )[0]


def gated_products(
    x: mx.array, weight: mx.array, gate: tuple[mx.array, int] | None = None
) -> mx.array:
    """Return ``x @ weight.T``, with ``x`` scaled by a sigmoid gate if given.

    Args:
        x: ``(tokens, width)`` float32 inputs; the width must be a multiple of 32.
        weight: ``(rows, width)`` float16 or float32 weights.
        gate: Gate as in :meth:`BlockRotation.__call__`.

    Returns:
        ``(tokens, rows)`` float32 products that do not depend on other tokens.
    """

    tokens, width = (int(size) for size in x.shape)
    rows = int(weight.shape[0])
    gates, start = (x, 0) if gate is None else gate
    return _input_products_kernel()(
        inputs=[
            x,
            gates,
            _meta(0 if gate is None else int(gates.shape[1]), start),
            weight,
        ],
        template=[
            ("INPUT", _PLAIN if gate is None else _SIGMOID),
            ("N", width),
            ("GROUP", _PRODUCT_ROWS),
            ("X", x.dtype),
        ],
        grid=(math.ceil(rows / _PRODUCT_ROWS) * 32, tokens, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(tokens, rows)],
        output_dtypes=[mx.float32],
    )[0]


class BlockRotation:
    """Rotation ``(Q kron H / sqrt(A)) (signs * x)`` of ``B`` blocks of ``A``.

    ``H`` is the Sylvester matrix of size ``A`` and ``Q`` an orthogonal
    ``(B, B)`` matrix stored with the weights.
    """

    def __init__(self, signs: mx.array, factor: mx.array):
        """Validate a rotation.

        Args:
            signs: ``(A * B,)`` signs.
            factor: ``(B, B)`` orthogonal matrix.

        Raises:
            ValueError: If the block length is not a power of two of at least 32.
        """

        self.blocks = int(factor.shape[0])
        width = int(signs.size)
        self.length = width // self.blocks
        if (
            self.length * self.blocks != width
            or self.length < 32
            or self.length & (self.length - 1)
        ):
            raise ValueError(f"cannot rotate width {width} in {self.blocks} blocks")
        self.signs = signs.astype(mx.float32)
        self.factor = factor.astype(mx.float32) / math.sqrt(self.length)

    def arrays(self) -> list[mx.array]:
        """Return the arrays the rotation keeps alive."""

        return [self.signs, self.factor]

    def __call__(
        self,
        x: mx.array,
        *,
        gate: tuple[mx.array, int] | None = None,
        soft_caps: mx.array | None = None,
    ) -> mx.array:
        """Rotate inputs, optionally gating them first.

        Args:
            x: ``(sources, tokens, width)`` float32 inputs; twice the width with
                ``soft_caps``.
            gate: ``(tokens, columns)`` float32 array and the first of the
                columns whose sigmoid scales the input.
            soft_caps: Caps of a soft gate, as in ``rotation.rotate_packed``.

        Returns:
            ``(sources, tokens, width)`` float16 rotated inputs.
        """

        width = self.blocks * self.length
        sources, tokens = int(x.shape[0]), int(x.shape[1])
        mode = (
            _SIGMOID if gate is not None else _SOFT if soft_caps is not None else _PLAIN
        )
        gates, start = (x, 0) if gate is None else gate
        return _rotate_kernel()(
            inputs=[
                x,
                gates,
                self.signs,
                self.factor,
                _meta(0 if gate is None else int(gates.shape[1]), start),
                _NO_CAPS if soft_caps is None else soft_caps,
            ],
            template=[
                ("INPUT", mode),
                ("A", self.length),
                ("B", self.blocks),
                ("SIMDGROUPS", _ROTATION_SIMDGROUPS),
                ("X", x.dtype),
            ],
            grid=(sources * tokens * _ROTATION_THREADS, 1, 1),
            threadgroup=(_ROTATION_THREADS, 1, 1),
            output_shapes=[(sources, tokens, width)],
            output_dtypes=[mx.float16],
        )[0]

    def inverse(self, y: mx.array) -> mx.array:
        """Return ``(rows, width)`` vectors in the unrotated basis."""

        blocks = y.astype(mx.float32).reshape(-1, self.blocks, self.length)
        restored = self.factor.T @ blocks @ sylvester(self.length)
        return restored.reshape(y.shape) * self.signs


_NO_CAPS = mx.ones((2,), dtype=mx.float32)


@lru_cache(maxsize=8)
def sylvester(size: int) -> mx.array:
    """Return the unscaled Sylvester Hadamard matrix of a power-of-two size."""

    matrix = mx.ones((1, 1), dtype=mx.float32)
    while int(matrix.shape[0]) < size:
        matrix = mx.concatenate(
            [
                mx.concatenate([matrix, matrix], axis=1),
                mx.concatenate([matrix, -matrix], axis=1),
            ]
        )
    return matrix


@lru_cache(maxsize=256)
def _meta(*values: int) -> mx.array:
    return mx.array(values, dtype=mx.uint32)


@lru_cache(maxsize=2)
def _dense_kernel(corrected: bool) -> Any:
    names = ["codes", "scales", "descriptors", "book", "x", "meta"]
    extra = _CORRECTION_EXTRA if corrected else _PLAIN_EXTRA
    return mx.fast.metal_kernel(
        name="native_tiled_dense" + ("_corrected" if corrected else ""),
        input_names=[*names, "up", "low"] if corrected else names,
        output_names=["y"],
        source=_DENSE_SOURCE.replace("EXTRA", extra),
        header=metal_header("tiled_matmul.metal"),
    )


@lru_cache(maxsize=2)
def _dense_dual_kernel(corrected: bool) -> Any:
    names = ["codes", "scales", "descriptors", "book", "x", "meta"]
    extra = _CORRECTION_EXTRA if corrected else _PLAIN_EXTRA
    return mx.fast.metal_kernel(
        name="native_tiled_dense_dual" + ("_corrected" if corrected else ""),
        input_names=[*names, "up", "low"] if corrected else names,
        output_names=["y"],
        source=_DENSE_DUAL_SOURCE.replace("EXTRA", extra),
        header=metal_header("tiled_matmul.metal"),
    )


@lru_cache(maxsize=1)
def _gate_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_rotation_gate_inputs",
        input_names=["x", "gate", "gate_layout"],
        output_names=["y"],
        source=_GATE_SOURCE,
        header=metal_header("block_rotation.metal"),
    )


@lru_cache(maxsize=1)
def _input_products_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_rotation_input_products",
        input_names=["x", "gate", "gate_layout", "weight"],
        output_names=["y"],
        source=_INPUT_PRODUCTS_SOURCE,
        header=metal_header("block_rotation.metal"),
    )


@lru_cache(maxsize=1)
def _expert_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_tiled_expert",
        input_names=[
            "codes",
            "scales",
            "layout",
            "book",
            "x",
            "experts",
            "order",
            "units",
            "meta",
        ],
        output_names=["y"],
        source=_EXPERT_SOURCE,
        header=metal_header("tiled_matmul.metal"),
    )


@lru_cache(maxsize=1)
def _expert_dual_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_tiled_expert_dual",
        input_names=[
            "codes",
            "scales",
            "layout",
            "book",
            "x",
            "experts",
            "order",
            "units",
            "meta",
        ],
        output_names=["y"],
        source=_EXPERT_DUAL_SOURCE,
        header=metal_header("tiled_matmul.metal"),
    )


@lru_cache(maxsize=1)
def _rotate_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_rotate_blocks",
        input_names=["x", "gate", "signs", "factor", "gate_layout", "caps"],
        output_names=["y"],
        source=_ROTATE_SOURCE,
        header=metal_header("block_rotation.metal"),
    )


_EMBEDDING_INPUTS = (
    "tokens",
    "tiers",
    "rows",
    "codes4",
    "scales4",
    "codes3",
    "scales3",
    "streams",
    "stream_scales",
    "plain",
    "book",
)

_EMBEDDING_SOURCE = """
    mlx_air::tiled_embedding<N>(
        tokens, tiers, rows, codes4, scales4, codes3, scales3, streams, stream_scales,
        plain, reinterpret_cast<const device half4*>(book), y,
        thread_position_in_grid.y, thread_position_in_grid.x);
"""


@lru_cache(maxsize=1)
def _embedding_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_tiled_embedding",
        input_names=list(_EMBEDDING_INPUTS),
        output_names=["y"],
        source=_EMBEDDING_SOURCE,
        header=metal_header("tiled_matmul.metal"),
    )


def decode_embedding(
    tokens: mx.array, tables: dict[str, mx.array], width: int
) -> mx.array:
    """Decode embedding rows stored in frequency tiers.

    Args:
        tokens: ``(count,)`` token ids.
        tables: ``tiers`` and ``rows`` per token, the 4-bit, 3-bit, trellis and
            plain rows with their scales, and the ``book`` from
                :func:`expand_book`.
        width: Columns of a row.

    Returns:
        ``(count, width)`` float32 rows in the stored basis.
    """

    count = int(tokens.shape[0])
    inputs = {"tokens": tokens.astype(mx.uint32), **tables}
    return _embedding_kernel()(
        inputs=[inputs[name] for name in _EMBEDDING_INPUTS],
        template=[("N", width)],
        grid=(width // 4, count, 1),
        threadgroup=(min(width // 4, 64), 1, 1),
        output_shapes=[(count, width)],
        output_dtypes=[mx.float32],
    )[0]
