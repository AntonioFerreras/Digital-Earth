// The cloud bench's probe field over its volumes (src/render/ProbeLayout.zig): which
// leaf a finest cell of its lattice lies in, found through a table of blocks of cells.
//
// Importing this module declares the field's globals next to those of
// clouds/bench_volume.slang.

module probe_field;

import clouds.bench_volume;

// ProbeLayout.zig's `blocks`: per block of BLOCK_CELLS finest cells per axis, x
// fastest, NO_LEAF, the leaf that covers it whole, or a leaf of level PAGE_LEVEL whose
// slot is its page.
public StructuredBuffer<uint> bench_probe_blocks;
// ProbeLayout.zig's `pages`: per finest cell of a block, x fastest, its leaf.
public StructuredBuffer<uint> bench_probe_pages;

// ProbeLayout.zig's `Leaf`, `block_level` and `page_level`.
public static const uint LEAF_SLOT_BITS = 27;
public static const uint NO_LEAF = 0xffffffff;
static const uint BLOCK_LEVEL = 3;
static const uint BLOCK_CELLS = 1u << BLOCK_LEVEL;
static const uint PAGE_LEVEL = 7;

// The leaf of finest cell `cell`: its slot in the low LEAF_SLOT_BITS, its level above
// them, or NO_LEAF.
public uint probe_leaf(uint3 cell)
{
    uint3 blocks = (bench.probe_cells.xyz + BLOCK_CELLS - 1) >> BLOCK_LEVEL;
    uint3 block = cell >> BLOCK_LEVEL;
    uint entry = bench_probe_blocks[block.x + blocks.x * (block.y + blocks.y * block.z)];
    if (entry == NO_LEAF || entry >> LEAF_SLOT_BITS != PAGE_LEVEL)
        return entry;
    uint3 within = cell & (BLOCK_CELLS - 1);
    uint page = entry & ((1u << LEAF_SLOT_BITS) - 1);
    return bench_probe_pages[page * BLOCK_CELLS * BLOCK_CELLS * BLOCK_CELLS + within.x + BLOCK_CELLS * (within.y + BLOCK_CELLS * within.z)];
}
