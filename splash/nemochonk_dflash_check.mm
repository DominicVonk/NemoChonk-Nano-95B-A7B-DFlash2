// Validates a trained NemoChonk DFlash2 checkpoint against Splash's real
// DraftCheckpointLoader + DFlashDraftLayout + loadDFlashDraftWeights, and
// benchmarks exact 1-pass DFlash2 draft latency on Metal (addLayers + addHead
// + addSelection at 2048 sliding-window ring).

#include "metal/MetalBackend.hpp"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightImages.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/RoPE.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::metal;
using namespace splash::model;
using namespace splash::ops;

namespace {

MetalBuffer allocShared(MetalBackend &backend, uint64_t bytes, const char *label) {
  MetalBuffer buf = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
  std::memset(buf.contents(), 0, bytes);
  return buf;
}

DFlashDraftLayout parseAndValidateConfig(const std::filesystem::path &configPath) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    if (!data) throw std::runtime_error("failed to read " + configPath.string());
    NSDictionary *d = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![d isKindOfClass:NSDictionary.class]) throw std::runtime_error("invalid config.json");

    NSArray *arch = d[@"architectures"];
    if (![arch isKindOfClass:NSArray.class] || arch.count != 1 || ![arch[0] isEqual:@"DFlash2DraftModel"])
      throw std::runtime_error("architectures must be [\"DFlash2DraftModel\"]");
    if (![d[@"hidden_size"] isEqual:@(NemoChonk::hiddenWidth)] ||
        ![d[@"vocab_size"] isEqual:@(NemoChonk::vocabulary)] ||
        ![d[@"head_dim"] isEqual:@(SPLASH_DRAFT_HEAD_DIMENSION)] ||
        ![d[@"sliding_window"] isEqual:@(ExecutionLimits::draftContextTokens)] ||
        ![d[@"hidden_act"] isEqual:@"silu"] ||
        ![d[@"attention_bias"] isEqual:@NO] ||
        ![d[@"tie_word_embeddings"] isEqual:@NO])
      throw std::runtime_error("top-level config mismatch");
    const double eps = [d[@"rms_norm_eps"] doubleValue];
    if (std::abs(eps - SPLASH_RMS_EPSILON) > 1e-12) throw std::runtime_error("rms_norm_eps must be 1e-6");

    NSDictionary *rope = d[@"rope_parameters"];
    if (![rope[@"rope_type"] isEqual:@"default"]) throw std::runtime_error("rope_type must be default");
    const float theta = [rope[@"rope_theta"] floatValue];

    NSDictionary *fc = d[@"dflash_config"];
    if (![fc[@"block_size"] isEqual:@(ExecutionLimits::draftQueryRows)] ||
        ![fc[@"conv_group_size"] isEqual:@(SPLASH_DRAFT_CONVOLUTION_GROUP)] ||
        ![fc[@"conv_kernel_size"] isEqual:@(SPLASH_DRAFT_CONVOLUTION_TAPS)] ||
        ![fc[@"selector_rank"] isEqual:@(SPLASH_DRAFT_SELECTOR_RANK)] ||
        ![fc[@"selector_top_k"] isEqual:@(SPLASH_DRAFT_CANDIDATES)])
      throw std::runtime_error("dflash_config geometry mismatch");

    NSArray *ids = fc[@"target_layer_ids"];
    std::vector<uint32_t> targetLayers;
    for (NSNumber *n in ids) targetLayers.push_back(n.unsignedIntValue);

    const uint32_t layers = [d[@"num_hidden_layers"] unsignedIntValue];
    const uint32_t inter = [d[@"intermediate_size"] unsignedIntValue];
    NSArray *layerTypes = d[@"layer_types"];
    if (layerTypes.count != layers) throw std::runtime_error("layer_types length mismatch");
    for (NSString *lt in layerTypes)
      if (![lt isEqual:@"sliding_attention"]) throw std::runtime_error("all layer_types must be sliding_attention");

    const DraftAttentionHeads heads{
        .query = [d[@"num_attention_heads"] unsignedIntValue],
        .kv = [d[@"num_key_value_heads"] unsignedIntValue],
        .causal = [d[@"is_causal"] boolValue],
    };
    return draftLayout(NemoChonk::hiddenWidth, NemoChonk::vocabulary, layers, inter, theta, targetLayers, heads);
  }
}

double medianMs(std::vector<double> vals) {
  std::sort(vals.begin(), vals.end());
  return vals[vals.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: nemochonk-dflash-check METALLIB DRAFT_CHECKPOINT_DIR [--rounds N]\n";
      return 1;
    }
    const std::string metallib = argv[1];
    const std::filesystem::path draftDir = argv[2];
    uint32_t rounds = 30;
    if (argc >= 5 && std::string(argv[3]) == "--rounds") rounds = static_cast<uint32_t>(std::stoul(argv[4]));

    const DFlashDraftLayout layout = parseAndValidateConfig(draftDir / "config.json");
    std::printf("Config VALID: layers=%u hidden=%u inter=%u Q=%u KV=%u head_dim=%u vocab=%u taps=%u causal=%d\n",
                layout.layers, layout.hiddenSize, layout.intermediateSize,
                layout.attentionSize / layout.attentionHeadDimension, layout.kvHeads,
                layout.attentionHeadDimension, layout.vocabularySize, layout.targetLayerCount,
                layout.causalAttention ? 1 : 0);

    MetalBackend backend(metallib);
    WeightImages images(backend, "dflash-check");
    DraftCheckpointLoader loader(backend, images, draftDir, layout);
    const bool hasMask = loader.hasMaskEmbedding();
    const DFlashDraftWeights weights = loadDFlashDraftWeights(backend, loader, layout);
    std::printf("DraftCheckpointLoader + loadDFlashDraftWeights PASS! allocated=%.2f MiB hasMaskEmbedding=%d\n",
                static_cast<double>(weights.actualAllocatedBytes) / (1024.0 * 1024.0), hasMask ? 1 : 0);

    // Build synthetic af4g64 LM head matching NemoChonk's 262144 x 3072 Q4 draft head
    const GgufPlaneBytes headSpec =
        ggufPlaneBytes(kQuantFormats[GGUF_FMT_AF4G64], layout.vocabularySize, layout.hiddenSize);
    MetalBuffer plane0 = allocShared(backend, headSpec.plane0, "head p0");
    MetalBuffer plane1 = headSpec.plane1 ? allocShared(backend, headSpec.plane1, "head p1") : MetalBuffer{};
    MetalBuffer meta = allocShared(backend, headSpec.meta, "head meta");
    BlockWeights headBlocks{};
    headBlocks.segments.push_back(
        QuantizedSegment::planes(GGUF_FMT_AF4G64, layout.vocabularySize, layout.hiddenSize, plane0, plane1, meta));
    Projection head(layout.vocabularySize, layout.hiddenSize, std::move(headBlocks));
    head.destination = FloatOutput::Float32;

    ExecutionPlans plans(backend.capabilities(), Int8Activations::Off);
    const DraftVocabulary subset64k{65536u, layout.vocabularySize};
    DFlashDraft draft(weights, backend, plans, head, subset64k,
                      LogitFinishValues{0.0f, layout.vocabularySize}, StopTokens{});

    auto tracker = std::make_shared<StateAllocationTracker>();
    DFlashDraftRing ring(backend, tracker, layout.stateLayout(), "bench ring");

    constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
    DFlashDecodeBuffers db{};
    db.linearScratch.input = allocShared(backend, 16ULL << 20, "lin input");
    db.linearScratch.sums = allocShared(backend, 4ULL << 20, "lin sums");
    db.linearScratch.partials = allocShared(backend, 64ULL << 20, "lin partials");
    db.linearScratch.counters = allocShared(backend, 1ULL << 20, "lin counters");
    db.hidden[0] = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "h0");
    db.hidden[1] = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "h1");
    db.normalized = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "norm");
    db.dynamic = allocShared(backend, uint64_t{kRows} * layout.dynamicSize * 2, "dyn");
    db.convolved = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "conv");
    db.proposalQkv = allocShared(backend, uint64_t{kRows} * layout.qkvSize * 2, "qkv");
    db.attention = allocShared(backend, 1ULL << 20, "attn");
    db.projected = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "proj");
    db.residual = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "res");
    db.intermediate = allocShared(backend, uint64_t{kRows} * layout.intermediateSize * 2, "inter");
    db.finalHidden = allocShared(backend, uint64_t{kRows} * layout.hiddenSize * 2, "finalH");
    db.logits = allocShared(backend, uint64_t{kRows} * layout.vocabularySize * 4, "logits");
    db.selectorHidden = allocShared(backend, uint64_t{kRows} * layout.selectorRank * 2, "selH");
    db.queryKeys = allocShared(backend, uint64_t{kRows} * layout.kvHeads * layout.attentionHeadDimension * 2, "qK");
    db.queryValues = allocShared(backend, uint64_t{kRows} * layout.kvHeads * layout.attentionHeadDimension * 2, "qV");
    db.ropeCos = allocShared(backend, uint64_t{kRows} * (layout.attentionHeadDimension / 2) * 4, "cos");
    db.ropeSin = allocShared(backend, uint64_t{kRows} * (layout.attentionHeadDimension / 2) * 4, "sin");
    db.gateScratch = allocShared(backend, uint64_t{kRows} * layout.intermediateSize * 2, "gate");
    db.persistentKeys.resize(layout.layers);
    db.persistentValues.resize(layout.layers);
    for (uint32_t l = 0; l < layout.layers; ++l) {
      for (uint32_t laneIdx = 0; laneIdx < ExecutionLimits::maximumBatchWidth; ++laneIdx) {
        db.persistentKeys[l][laneIdx] = ring.layers()[l].keys;
        db.persistentValues[l][laneIdx] = ring.layers()[l].values;
      }
    }

    const MetalBuffer lengthsBuf = allocShared(backend, sizeof(DraftAttentionBatchParams), "cache len");
    const std::array<uint32_t, 1> cacheLens{ExecutionLimits::draftContextTokens};
    DraftAttention::writeLengths(lengthsBuf, cacheLens, plans.draftAttention(layout.attentionShape(), 1));

    const DraftSelectorWorkspace sw = DraftSelector::workspace(SPLASH_DRAFT_PROPOSAL_TOKENS);
    DraftSelectorBuffers sb{};
    sb.logits = db.logits;
    sb.partialIds = allocShared(backend, sw.partialIdsBytes, "pIds");
    sb.partialValues = allocShared(backend, sw.partialValuesBytes, "pVals");
    sb.candidates = allocShared(backend, sw.candidatesBytes, "cands");
    sb.unary = allocShared(backend, sw.unaryBytes, "unary");
    sb.selectorHidden = db.selectorHidden;
    sb.chainTokens = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TREE_CHAIN_TOKENS * 4, "ct");
    sb.chainRates = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4, "cr");
    sb.treeTokens = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * 4, "tt");
    sb.trees = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * sizeof(SplashTreeRow), "tr");
    sb.treeScores = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * 8, "ts");
    sb.treeSizes = allocShared(backend, ExecutionLimits::maximumBatchWidth * 4, "tsz");
    sb.treeDraws = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * SPLASH_TREE_CHILDREN, "td");
    sb.treeNext = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_CANDIDATES * 4, "tn");
    sb.treeCaps = allocShared(backend, ExecutionLimits::maximumBatchWidth * SPLASH_TARGET_VERIFY_ROWS * 4, "tc");

    DraftTreeLane lane{};
    lane.anchor = 1024u;
    lane.depth = SPLASH_DRAFT_PROPOSAL_TOKENS;
    lane.children = 1u;
    const std::array<DraftTreeLane, 1> lanesArr{lane};
    const DFlashDraftStep fullStep{cacheLens, lanesArr, DraftVocabulary{}};
    const DFlashDraftStep sub64Step{cacheLens, lanesArr, subset64k};

    auto bench = [&](const char *name, auto &&fn) {
      std::vector<double> gpuMs, wallMs;
      for (uint32_t r = 0; r < 5 + rounds; ++r) {
        CommandGraph g;
        fn(g);
        const CommandTiming t = backend.submitCommandAsync(g.command()).wait();
        if (r >= 5) {
          gpuMs.push_back(t.gpuSeconds * 1000.0);
          wallMs.push_back(t.wallSeconds * 1000.0);
        }
      }
      std::printf("  %-42s | med_gpu=%5.2f ms | med_wall=%5.2f ms\n", name, medianMs(gpuMs), medianMs(wallMs));
    };

    std::printf("\n=== Splash Metal DFlash2 1-pass Benchmark (ctx=2048 ring, 1 lane, block=8) ===\n");
    bench("5-layer DFlash2 backbone (addLayers)", [&](CommandGraph &g) {
      draft.addMaskRows(g, db.hidden[0], 1);
      draft.addLayers(g, db, 1, lengthsBuf);
    });
    bench("Full 1-pass (layers + 262K Q4 head + sel)", [&](CommandGraph &g) {
      draft.addMaskRows(g, db.hidden[0], 1);
      draft.addLayers(g, db, 1, lengthsBuf);
      draft.addHead(g, db, fullStep);
      draft.addSelection(g, sb, fullStep);
    });
    bench("Full 1-pass (layers + 64K Q4 sub + sel)", [&](CommandGraph &g) {
      draft.addMaskRows(g, db.hidden[0], 1);
      draft.addLayers(g, db, 1, lengthsBuf);
      draft.addHead(g, db, sub64Step);
      draft.addSelection(g, sb, sub64Step);
    });
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
