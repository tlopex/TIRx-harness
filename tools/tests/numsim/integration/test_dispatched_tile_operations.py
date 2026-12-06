"""CUDA tile operations run as the instructions TIRx's TileDispatch selects."""

import numpy as np

from tirx_harness import numsim
from tvm_tirx.backend.cuda.axis import Axis
from tvm_tirx.script import tirx as T
from tvm_tirx.tirx.layout import S, TileLayout

_REGISTERS = TileLayout(S[(4, 32, 3, 4) : (1 @ Axis.wid_in_wg, 1 @ Axis.laneid, 4, 1)])


@T.function(private=True)
def plus_one(value: T.float32) -> T.float32:
    return value + T.float32(1)


@T.function
def tile_add_one(
    source: T.Tensor((4, 32, 3, 4), "float32", align=16),
    output: T.Tensor((4, 32, 3, 4), "float32", align=16),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    registers = T.alloc_local((4, 32, 3, 4), "float32", layout=_REGISTERS)
    T.cuda.tile.apply(T.ptx["ld.global.v4.b32"], registers, source, scope="warpgroup")
    T.cuda.tile.ewise(plus_one, registers, registers, scope="warpgroup")
    T.cuda.tile.apply(T.ptx["st.global.v4.b32"], output, registers, scope="warpgroup")


def test_register_tile_operations_run_as_their_dispatched_instructions(tmp_path):
    source = np.random.default_rng(0).random((4, 32, 3, 4), dtype=np.float32)
    module = numsim.transpile(tile_add_one, cache_dir=tmp_path)
    result = numsim.Engine().run(
        module,
        {"source": source, "output": np.zeros_like(source)},
        outputs=("output",),
    )
    np.testing.assert_array_equal(result.outputs["output"], source + np.float32(1))


@T.function
def tma_add_one(
    source: T.Tensor((8, 32), "float32", align=16),
    output: T.Tensor((8, 32), "float32", align=16),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((8, 32), "float32", layout="default", align=128)
    mbar = T.alloc_shared((1,), "uint64", align=8)
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(mbar.ptr_to([0]), T.uint32(1))
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(mbar.ptr_to([0]), T.uint32(1024))
    T.ptx.fence.proxy.async_.shared__cta()
    T.cuda.cta_sync()
    if lane == 0:
        T.cuda.tile.apply(
            T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
            shared,
            source,
            box=(8, 32),
            coords=(0, 0),
            mbar=mbar.ptr_to([0]),
        )
    T.cuda.mbarrier_wait(mbar.ptr_to([0]), 0)
    for row in range(8):
        shared[row, lane] = shared[row, lane] + 1
    T.ptx.fence.proxy.async_.shared__cta()
    T.cuda.cta_sync()
    if lane == 0:
        T.cuda.tile.apply(
            T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"],
            output,
            shared,
            box=(8, 32),
            coords=(0, 0),
        )
        T.ptx.cp.async_.bulk.commit_group()
        T.ptx.cp.async_.bulk.wait_group(0)
    T.cuda.cta_sync()


def test_tma_tile_operations_use_their_host_encoded_tensor_maps(tmp_path):
    source = np.arange(256, dtype=np.float32).reshape(8, 32)
    module = numsim.transpile(tma_add_one, cache_dir=tmp_path)
    result = numsim.Engine().run(
        module,
        {"source": source, "output": np.zeros_like(source)},
        outputs=("output",),
    )
    np.testing.assert_array_equal(result.outputs["output"], source + 1)


_TMEM_COLS = 4
_ROWS = TileLayout(S[(128, _TMEM_COLS) : (1 @ Axis.tid_in_wg, 1)])


@T.function
def tmem_round_trip(
    source: T.Tensor((128, _TMEM_COLS), "float32"),
    output: T.Tensor((128, _TMEM_COLS), "float32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    tx = T.cuda.thread_idx("x")
    warp = T.cuda.warp_id()
    tmem_addr = T.alloc_shared([1], "uint32", layout="default")
    if warp == 0:
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(tmem_addr), T.uint32(32))
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()
    tmem = T.cuda.decl_tmem(
        tmem_addr[0],
        ty_args=[T.Tensor((128, _TMEM_COLS), "float32", scope="tmem",
                          layout=TileLayout(S[(128, _TMEM_COLS) : (1 @ Axis.TLane, 1 @ Axis.TCol)]))],
    )
    values = T.alloc_local(_TMEM_COLS, "float32", layout="default")
    back = T.alloc_local(_TMEM_COLS, "float32", layout="default")
    for c in T.unroll(_TMEM_COLS):
        values[c] = source[tx, c]
    rows = values.view(128, _TMEM_COLS, layout=_ROWS)
    rows_back = back.view(128, _TMEM_COLS, layout=_ROWS)
    T.cuda.tile.apply(T.ptx["tcgen05.st.sync.aligned.32x32b.x4.b32"], tmem.view(4, 32, _TMEM_COLS),
                      rows.view(4, 32, _TMEM_COLS), scope="warpgroup")
    T.ptx.tcgen05.wait__st.sync.aligned()
    T.cuda.tile.apply(T.ptx["tcgen05.ld.sync.aligned.32x32b.x4.b32"], rows_back.view(4, 32, _TMEM_COLS),
                      tmem.view(4, 32, _TMEM_COLS), scope="warpgroup")
    T.ptx.tcgen05.wait__ld.sync.aligned()
    for c in T.unroll(_TMEM_COLS):
        output[tx, c] = back[c]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], T.uint32(32))


def test_tmem_tensor_views_run_through_their_addresses(tmp_path):
    """A TMEM tensor (T.cuda.decl_tmem) is used only through its address after
    TileDispatch; NumSim runs it as the raw tcgen05 addresses it lowers to."""
    source = np.random.default_rng(0).random((128, _TMEM_COLS), dtype=np.float32)
    module = numsim.transpile(tmem_round_trip, cache_dir=tmp_path)
    result = numsim.Engine().run(
        module,
        {"source": source, "output": np.zeros_like(source)},
        outputs=("output",),
    )
    np.testing.assert_array_equal(result.outputs["output"], source)
