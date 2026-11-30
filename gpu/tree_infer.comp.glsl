#version 450
// boost GPU forward pass, GLSL/SPIR-V sibling of gpu_infer.cu's CUDA kernel — one invocation
// per row (the lane = the Web node id, Web.pmapAt/preduceAt licensed independence). A split node
// is the tCmp comparison (row_bins[feature] <= bin), a leaf is the aAdd accumulate — the same two
// ops song/Song/Simt.lean's opToSpv renders byte-exact to OpSLessThan(177)/OpIAdd(128).

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer FeatureBuf { int feature[]; };
layout(std430, binding = 1) readonly buffer BinBuf { int bin_[]; };
// One uint per node (widened from the on-disk u8, host-side) — a MISSING_BIN row on the split
// feature ignores the `<=` comparison and routes by this learned direction instead
// (FlatEnsemble::predict_row's exact rule; boost::MISSING_BIN = 0xFFFFFFFFu).
layout(std430, binding = 2) readonly buffer MissingLeftBuf { uint missing_left[]; };
layout(std430, binding = 3) readonly buffer LeftBuf { int left[]; };
layout(std430, binding = 4) readonly buffer RightBuf { int right[]; };
layout(std430, binding = 5) readonly buffer ValueBuf { double value[]; };
layout(std430, binding = 6) readonly buffer TreeOffsetBuf { int tree_offset[]; };
layout(std430, binding = 7) readonly buffer RowBinsBuf { uint row_bins[]; };
layout(std430, binding = 8) writeonly buffer OutBuf { double out_preds[]; };

layout(push_constant) uniform Params {
    int n_trees;
    int n_features;
    int n_rows;
    double learning_rate;
    double base_score;
} params;

void main() {
    uint row = gl_GlobalInvocationID.x;
    if (row >= uint(params.n_rows)) return;

    double accum = 0.0;
    for (int t = 0; t < params.n_trees; ++t) {
        int node = tree_offset[t];
        while (feature[node] >= 0) {
            int f = feature[node];
            int b = bin_[node];
            uint rowBin = row_bins[row * uint(params.n_features) + uint(f)];
            bool goesLeft = (rowBin == 0xFFFFFFFFu) ? (missing_left[node] != 0u) : (int(rowBin) <= b);
            if (goesLeft) {
                node = left[node];
            } else {
                node = right[node];
            }
        }
        accum += value[node]; // the aAdd accumulate
    }

    out_preds[row] = params.base_score + params.learning_rate * accum;
}
