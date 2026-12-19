#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"

#include <mach/mach.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using splash::metal::CommandTiming;
using splash::metal::MetalBackend;
using splash::model::NemoChonk;
using splash::model::NemoExpertStreaming;

namespace {

constexpr uint32_t kReqMagic = 0x4E434558u;       // "NCEX" (single sequence)
constexpr uint32_t kRespMagic = 0x4E434853u;      // "NCHS"
constexpr uint32_t kBatchReqMagic = 0x4E434258u;  // "NCBX" (multi-lane batch)
constexpr uint32_t kBatchRespMagic = 0x4E434248u; // "NCBH"
constexpr uint32_t kNumTaps = static_cast<uint32_t>(NemoChonk::draftTapLayers.size());
constexpr uint32_t kHidden = NemoChonk::hiddenWidth;

double currentRssGiB() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<double>(info.phys_footprint) / (1024.0 * 1024.0 * 1024.0);
  }
  return 0.0;
}

float bf16ToFloat(uint16_t b) noexcept {
  const uint32_t u = uint32_t{b} << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool readExact(int fd, void *buf, size_t n) {
  auto *p = static_cast<uint8_t *>(buf);
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd, p + got, n - got);
    if (r == 0) return false;
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("read failed: ") + std::strerror(errno));
    }
    got += static_cast<size_t>(r);
  }
  return true;
}

void writeExact(int fd, const void *buf, size_t n) {
  const auto *p = static_cast<const uint8_t *>(buf);
  size_t sent = 0;
  while (sent < n) {
    const ssize_t w = ::write(fd, p + sent, n - sent);
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("write failed: ") + std::strerror(errno));
    }
    sent += static_cast<size_t>(w);
  }
}

struct ExtractTiming {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
};

ExtractTiming extractBatch(NemoChonk &model, const std::vector<std::vector<uint32_t>> &lanePages, uint32_t capacity,
                           const std::vector<std::vector<uint32_t>> &seqs,
                           std::vector<std::vector<uint16_t>> &outHiddens) {
  const uint32_t count = static_cast<uint32_t>(seqs.size());
  if (!count || count > lanePages.size())
    throw std::invalid_argument("batch size exceeds configured lanes: " + std::to_string(count));
  outHiddens.resize(count);
  std::vector<uint32_t> offsets(count, 0u);
  for (uint32_t l = 0; l < count; ++l) {
    const uint32_t seqLen = static_cast<uint32_t>(seqs[l].size());
    if (!seqLen || seqLen > model.context())
      throw std::invalid_argument("sequence length out of bounds: " + std::to_string(seqLen));
    for (uint32_t id : seqs[l]) {
      if (id >= NemoChonk::vocabulary)
        throw std::invalid_argument("token id out of vocabulary: " + std::to_string(id));
    }
    outHiddens[l].resize(uint64_t{seqLen} * kNumTaps * kHidden);
    model.reset(false, l);
  }

  ExtractTiming total{};
  std::vector<NemoChonk::LaneSubmit> items;
  std::vector<uint32_t> itemLaneIdx;
  items.reserve(count);
  itemLaneIdx.reserve(count);

  while (true) {
    uint32_t active = 0;
    uint32_t remainingTotal = 0;
    for (uint32_t l = 0; l < count; ++l) {
      const uint32_t rem = static_cast<uint32_t>(seqs[l].size()) - offsets[l];
      if (rem > 0) {
        ++active;
        remainingTotal += rem;
      }
    }
    if (active == 0) break;

    items.clear();
    itemLaneIdx.clear();
    uint32_t budget = capacity;
    uint32_t activeLeft = active;
    uint32_t totalRows = 0;
    for (uint32_t l = 0; l < count; ++l) {
      const uint32_t rem = static_cast<uint32_t>(seqs[l].size()) - offsets[l];
      if (!rem) continue;
      uint32_t take = rem;
      if (remainingTotal > capacity) {
        const uint32_t fair = std::max<uint32_t>(1u, budget / activeLeft);
        take = std::min<uint32_t>(rem, fair);
      }
      take = std::min<uint32_t>(take, budget);
      if (!take) break;
      items.push_back(NemoChonk::LaneSubmit{
          l, std::span<const uint32_t>(seqs[l].data() + offsets[l], take), false, lanePages[l], 0u, {}, 0u});
      itemLaneIdx.push_back(l);
      budget -= take;
      --activeLeft;
      totalRows += take;
    }

    const CommandTiming t = model.submitBatch(items, {}, NemoChonk::Phase::Prefill).wait();
    const auto chunkHidden = model.capturedHidden(totalRows);
    uint32_t rowOff = 0;
    for (size_t i = 0; i < items.size(); ++i) {
      const uint32_t l = itemLaneIdx[i];
      const uint32_t n = static_cast<uint32_t>(items[i].tokens.size());
      model.finishStep(l, false);
      const size_t elems = size_t{n} * kNumTaps * kHidden;
      std::memcpy(outHiddens[l].data() + size_t{offsets[l]} * kNumTaps * kHidden,
                  chunkHidden.data() + size_t{rowOff} * kNumTaps * kHidden, elems * sizeof(uint16_t));
      offsets[l] += n;
      rowOff += n;
    }
    total.gpuSeconds += t.gpuSeconds;
    total.wallSeconds += t.wallSeconds;
  }
  return total;
}

void serveStream(int inFd, int outFd, NemoChonk &model, const std::vector<std::vector<uint32_t>> &lanePages,
                 uint32_t capacity) {
  std::vector<std::vector<uint32_t>> batchSeqs;
  std::vector<std::vector<uint16_t>> batchHidden;
  std::vector<uint8_t> singleMask;
  uint64_t totalSeqs = 0;
  uint64_t totalToks = 0;
  double totalWall = 0.0;
  uint64_t nextLog = 50;

  while (true) {
    uint32_t hdr[2]{};
    if (!readExact(inFd, hdr, sizeof(hdr))) break;
    if (hdr[0] == kReqMagic) {
      const uint32_t seqLen = hdr[1];
      if (seqLen == 0) break;
      batchSeqs.resize(1);
      batchSeqs[0].resize(seqLen);
      singleMask.resize(seqLen);
      if (!readExact(inFd, batchSeqs[0].data(), uint64_t{seqLen} * sizeof(uint32_t)))
        throw std::runtime_error("unexpected EOF reading input_ids");
      if (!readExact(inFd, singleMask.data(), seqLen))
        throw std::runtime_error("unexpected EOF reading loss_mask");

      const auto t0 = std::chrono::steady_clock::now();
      extractBatch(model, lanePages, capacity, batchSeqs, batchHidden);
      const uint32_t respHdr[4] = {kRespMagic, seqLen, kNumTaps, kHidden};
      writeExact(outFd, respHdr, sizeof(respHdr));
      writeExact(outFd, batchSeqs[0].data(), uint64_t{seqLen} * sizeof(uint32_t));
      writeExact(outFd, singleMask.data(), seqLen);
      writeExact(outFd, batchHidden[0].data(), batchHidden[0].size() * sizeof(uint16_t));
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      totalSeqs += 1;
      totalToks += seqLen;
      totalWall += dt;
    } else if (hdr[0] == kBatchReqMagic) {
      const uint32_t count = hdr[1];
      if (count == 0) break;
      if (count > lanePages.size())
        throw std::runtime_error("batch count exceeds extractor lanes: " + std::to_string(count));
      std::vector<uint32_t> lens(count);
      if (!readExact(inFd, lens.data(), uint64_t{count} * sizeof(uint32_t)))
        throw std::runtime_error("unexpected EOF reading batch lengths");
      batchSeqs.resize(count);
      uint64_t batchToks = 0;
      for (uint32_t i = 0; i < count; ++i) {
        batchSeqs[i].resize(lens[i]);
        if (!readExact(inFd, batchSeqs[i].data(), uint64_t{lens[i]} * sizeof(uint32_t)))
          throw std::runtime_error("unexpected EOF reading batch input_ids");
        batchToks += lens[i];
      }

      const auto t0 = std::chrono::steady_clock::now();
      extractBatch(model, lanePages, capacity, batchSeqs, batchHidden);
      const uint32_t respHdr[4] = {kBatchRespMagic, count, kNumTaps, kHidden};
      writeExact(outFd, respHdr, sizeof(respHdr));
      writeExact(outFd, lens.data(), uint64_t{count} * sizeof(uint32_t));
      for (uint32_t i = 0; i < count; ++i) {
        writeExact(outFd, batchHidden[i].data(), batchHidden[i].size() * sizeof(uint16_t));
      }
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      totalSeqs += count;
      totalToks += batchToks;
      totalWall += dt;
    } else {
      throw std::runtime_error("invalid request magic: " + std::to_string(hdr[0]));
    }

    if (totalSeqs >= nextLog) {
      std::fprintf(stderr, "[extractor] seqs=%llu toks=%llu avg=%.1f tok/s footprint=%.2f GiB\n",
                   static_cast<unsigned long long>(totalSeqs), static_cast<unsigned long long>(totalToks),
                   totalWall > 0.0 ? static_cast<double>(totalToks) / totalWall : 0.0, currentRssGiB());
      std::fflush(stderr);
      nextLog = totalSeqs + 200;
    }
  }
  std::fprintf(stderr, "[extractor] done: seqs=%llu toks=%llu avg=%.1f tok/s footprint=%.2f GiB\n",
               static_cast<unsigned long long>(totalSeqs), static_cast<unsigned long long>(totalToks),
               totalWall > 0.0 ? static_cast<double>(totalToks) / totalWall : 0.0, currentRssGiB());
  std::fflush(stderr);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: nemochonk-extract METALLIB MODEL_DIR "
                   "[--weights auto|original] [--expert-memory-gb N] [--max-context N] [--chunk N] "
                   "[--lanes N] [--socket PATH] [--bench-seqs N --bench-len L]\n";
      return 1;
    }
    const std::string metallib = argv[1];
    const std::string modelDir = argv[2];
    bool quantizeTrunk = true;
    uint64_t expertMemBytes = 34ULL << 30;
    uint32_t maxContext = 2048;
    uint32_t chunkSize = 2048;
    uint32_t numLanes = 4;
    std::string socketPath;
    uint32_t benchSeqs = 0;
    uint32_t benchLen = 512;

    for (int i = 3; i < argc; i += 2) {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(argv[i]) + " requires a value");
      const std::string opt = argv[i];
      const std::string val = argv[i + 1];
      if (opt == "--weights") {
        if (val == "auto") quantizeTrunk = true;
        else if (val == "original") quantizeTrunk = false;
        else throw std::invalid_argument("invalid --weights: " + val);
      } else if (opt == "--expert-memory-gb") {
        expertMemBytes = static_cast<uint64_t>(std::stoull(val)) << 30;
      } else if (opt == "--max-context") {
        maxContext = static_cast<uint32_t>(std::stoul(val));
      } else if (opt == "--chunk") {
        chunkSize = static_cast<uint32_t>(std::stoul(val));
      } else if (opt == "--lanes") {
        numLanes = static_cast<uint32_t>(std::stoul(val));
      } else if (opt == "--socket") {
        socketPath = val;
      } else if (opt == "--bench-seqs") {
        benchSeqs = static_cast<uint32_t>(std::stoul(val));
      } else if (opt == "--bench-len") {
        benchLen = static_cast<uint32_t>(std::stoul(val));
      } else {
        throw std::invalid_argument("unknown option: " + opt);
      }
    }
    if (!numLanes || numLanes > 8) throw std::invalid_argument("lanes must be 1..8");

    MetalBackend backend(metallib);
    NemoExpertStreaming streaming{};
    streaming.memoryBytes = expertMemBytes;

    std::fprintf(stderr,
                 "[extractor] loading NemoChonk (%s, expert_mem=%llu GiB, max_ctx=%u, chunk=%u, lanes=%u, taps=[%u,%u,%u,%u,%u])...\n",
                 quantizeTrunk ? "auto/Q8" : "original", static_cast<unsigned long long>(expertMemBytes >> 30),
                 maxContext, chunkSize, numLanes, NemoChonk::draftTapLayers[0], NemoChonk::draftTapLayers[1],
                 NemoChonk::draftTapLayers[2], NemoChonk::draftTapLayers[3], NemoChonk::draftTapLayers[4]);
    std::fflush(stderr);

    NemoChonk model(backend, modelDir, maxContext, chunkSize, 0, numLanes, quantizeTrunk, streaming);
    model.setCaptureHidden(true);

    const double allocGiB =
        static_cast<double>(backend.memoryStats().allocatedBytes) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr, "[extractor] ready! metal=%.2f GiB phys_footprint=%.2f GiB streamsExperts=%d\n", allocGiB,
                 currentRssGiB(), model.streamsExperts() ? 1 : 0);
    std::fflush(stderr);

    const uint32_t perLanePages = NemoChonk::pageCount(maxContext);
    std::vector<std::vector<uint32_t>> lanePages(numLanes);
    for (uint32_t l = 0; l < numLanes; ++l) {
      lanePages[l].resize(perLanePages);
      std::iota(lanePages[l].begin(), lanePages[l].end(), l * perLanePages);
    }

    if (benchSeqs > 0) {
      const uint32_t batches = (benchSeqs + numLanes - 1) / numLanes;
      double totalGpu = 0.0, totalWall = 0.0;
      uint64_t timedToks = 0;
      uint64_t nonFinite = 0;
      std::array<double, kNumTaps> layerRmsSum{};
      std::array<double, kNumTaps> layerCosPrev{};

      for (uint32_t b = 0; b < batches; ++b) {
        const uint32_t cnt = std::min<uint32_t>(numLanes, benchSeqs - b * numLanes);
        std::vector<std::vector<uint32_t>> seqs(cnt, std::vector<uint32_t>(benchLen));
        for (uint32_t l = 0; l < cnt; ++l) {
          seqs[l][0] = 1u;
          uint32_t st = 0x9e3779b9u * (b * numLanes + l + 1u);
          for (uint32_t i = 1; i < benchLen; ++i) {
            st = st * 1664525u + 1013904223u;
            seqs[l][i] = 1200u + ((st >> 16) % 28000u);
          }
        }
        std::vector<std::vector<uint16_t>> hiddens;
        const auto t0 = std::chrono::steady_clock::now();
        const ExtractTiming et = extractBatch(model, lanePages, chunkSize, seqs, hiddens);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (b > 0 || batches == 1) {
          totalGpu += et.gpuSeconds;
          totalWall += wall;
          timedToks += uint64_t{cnt} * benchLen;
        }
        if (b == batches - 1) {
          const auto &h0 = hiddens[0];
          for (uint32_t t = 0; t < benchLen; ++t) {
            for (uint32_t tap = 0; tap < kNumTaps; ++tap) {
              const uint16_t *row = h0.data() + (uint64_t{t} * kNumTaps + tap) * kHidden;
              double sq = 0.0;
              for (uint32_t c = 0; c < kHidden; ++c) {
                const float v = bf16ToFloat(row[c]);
                if (!std::isfinite(v)) ++nonFinite;
                sq += double(v) * double(v);
              }
              layerRmsSum[tap] += std::sqrt(sq / double(kHidden));
            }
            for (uint32_t tap = 1; tap < kNumTaps; ++tap) {
              const uint16_t *pa = h0.data() + (uint64_t{t} * kNumTaps + (tap - 1)) * kHidden;
              const uint16_t *pb = h0.data() + (uint64_t{t} * kNumTaps + tap) * kHidden;
              double dot = 0.0, na = 0.0, nb = 0.0;
              for (uint32_t c = 0; c < kHidden; ++c) {
                const double fa = bf16ToFloat(pa[c]), fb = bf16ToFloat(pb[c]);
                dot += fa * fb;
                na += fa * fa;
                nb += fb * fb;
              }
              layerCosPrev[tap] += dot / (std::sqrt(na * nb) + 1e-12);
            }
          }
        }
      }
      std::printf(
          "BENCH seqs=%u lanes=%u len=%u chunk=%u | gpu=%.1f tok/s | wall=%.1f tok/s | nonfinite=%llu | metal=%.2f GiB | footprint=%.2f GiB\n",
          benchSeqs, numLanes, benchLen, chunkSize, double(timedToks) / totalGpu, double(timedToks) / totalWall,
          static_cast<unsigned long long>(nonFinite),
          static_cast<double>(backend.memoryStats().allocatedBytes) / (1024.0 * 1024.0 * 1024.0), currentRssGiB());
      for (uint32_t tap = 0; tap < kNumTaps; ++tap) {
        std::printf("  tap[%u] layer=%2u | mean_rms=%.4f | cos_with_prev=%.4f\n", tap, NemoChonk::draftTapLayers[tap],
                    layerRmsSum[tap] / double(benchLen), tap > 0 ? layerCosPrev[tap] / double(benchLen) : 1.0);
      }
      return nonFinite == 0 ? 0 : 2;
    }

    if (!socketPath.empty()) {
      ::unlink(socketPath.c_str());
      const int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
      if (srv < 0) throw std::runtime_error("socket() failed");
      sockaddr_un addr{};
      addr.sun_family = AF_UNIX;
      if (socketPath.size() >= sizeof(addr.sun_path))
        throw std::invalid_argument("socket path too long");
      std::strncpy(addr.sun_path, socketPath.c_str(), sizeof(addr.sun_path) - 1);
      if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0)
        throw std::runtime_error("bind() failed");
      if (::listen(srv, 1) != 0) throw std::runtime_error("listen() failed");
      std::fprintf(stderr, "[extractor] listening on unix socket %s\n", socketPath.c_str());
      std::fflush(stderr);
      const int client = ::accept(srv, nullptr, nullptr);
      if (client < 0) throw std::runtime_error("accept() failed");
      serveStream(client, client, model, lanePages, chunkSize);
      ::close(client);
      ::close(srv);
      ::unlink(socketPath.c_str());
    } else {
      serveStream(STDIN_FILENO, STDOUT_FILENO, model, lanePages, chunkSize);
    }
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[extractor] fatal: %s\n", ex.what());
    return 1;
  }
}
