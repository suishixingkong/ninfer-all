#include "models/qwen4_exp/expert_cache.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/host_pages.h"
#include "core/pinned_memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kAlign = 256;
// Zero bytes after every slot's down matrix, which the expert matrix kernel reads past a down
// row's end (expert_stream.cpp says why they must be zeros, not the next slot's gate).
constexpr std::uint64_t kTail = 256;

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

// Reads an ExpertLocation's runs from the artifact's files through persistent streams.
struct ExpertFileReader {
    const std::vector<std::filesystem::path>& files;
    std::vector<std::unique_ptr<std::ifstream>> streams;

    explicit ExpertFileReader(const std::vector<std::filesystem::path>& paths)
        : files(paths), streams(paths.size()) {}

    void read(const ExpertLocation& location, std::byte* destination) {
        std::uint64_t written = 0;
        for (const auto& run : location.runs) {
            if (run.bytes == 0) { continue; }
            if (run.file >= files.size()) {
                throw std::runtime_error("slim experts: artifact run file index out of range");
            }
            auto& stream = streams[run.file];
            if (stream == nullptr) {
                stream = std::make_unique<std::ifstream>(files[run.file], std::ios::binary);
                if (!*stream) {
                    throw std::runtime_error("slim experts: cannot open " +
                                             files[run.file].string());
                }
            }
            stream->clear();
            stream->seekg(static_cast<std::streamoff>(run.offset));
            stream->read(reinterpret_cast<char*>(destination + written),
                         static_cast<std::streamsize>(run.bytes));
            if (!*stream || std::uint64_t(stream->gcount()) != run.bytes) {
                throw std::runtime_error("slim experts: short artifact read from " +
                                         files[run.file].string());
            }
            written += run.bytes;
        }
        if (written != location.bytes) {
            throw std::runtime_error("slim experts: artifact runs do not cover the expert");
        }
    }
};

struct ExpertReadTask {
    const ExpertLocation* location = nullptr;
    std::byte* destination         = nullptr;
};

// Reads expert runs into their host cells from a few worker threads (each with its own streams).
void read_expert_tasks(const std::vector<std::filesystem::path>& files,
                       const std::vector<ExpertReadTask>& tasks) {
    if (tasks.empty()) { return; }
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const std::size_t workers =
        std::min<std::size_t>(std::min<unsigned>(hw, 16U), tasks.size());
    if (workers <= 1) {
        ExpertFileReader reader(files);
        for (const auto& task : tasks) { reader.read(*task.location, task.destination); }
        return;
    }
    std::atomic<std::size_t> next{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        threads.emplace_back([&] {
            try {
                ExpertFileReader reader(files);
                for (;;) {
                    const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= tasks.size()) { break; }
                    reader.read(*tasks[i].location, tasks[i].destination);
                }
            } catch (...) {
                std::lock_guard lock(error_mutex);
                if (!error) { error = std::current_exception(); }
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
    if (error) { std::rethrow_exception(error); }
}

} // namespace

struct ExpertCache::Layer {
    ExpertCacheLayer banks;
    std::uint32_t slots      = 0;
    std::uint64_t slot_bytes = 0;
    DeviceBuffer storage;
    // Slots from base_slots on live in `extra`, allocated by grow() once startup is done, and the
    // extra_slots after those in the lent buffers' blocks, from lent_first on (lend()).
    DeviceBuffer extra;
    std::uint32_t base_slots = 0, extra_slots = 0, lent_first = 0;
    struct Block {
        std::byte* base     = nullptr;
        std::uint32_t count = 0;
    };

    std::array<Block, 4> lent{};
    std::vector<std::int32_t> slot_of;   // a held or pending expert's slot, else -1
    std::vector<std::int32_t> expert_of; // a slot's held or pending expert, else -1
    std::vector<std::int32_t> free_slots;
    std::vector<unsigned char> pending;  // its copy is in flight: the tables still read the host
    std::vector<std::uint64_t> total;
    // Decode/verification routes since the last profile refresh (prompt routes excluded).
    std::vector<std::uint64_t> recent;
    // Admitted by the misses since the last observe: its routes then were misses.
    std::vector<unsigned char> fresh;
    std::vector<std::uint32_t> miss_streak;
    std::vector<std::uint32_t> miss_pass;
    bool handed_over = false;
    bool dirty       = false;
    std::vector<const void*> current[3];
    std::size_t staging = 0; // byte offset of its three tables in the pinned staging
    // Slim host placement: the layer's pinned host pool (cells with the slot's layout, padded to
    // host pages), the cell stride and each expert's cell (-1: none, the expert is GPU-only).
    std::unique_ptr<HostPages> host_pages;
    std::size_t host_stride = 0;
    std::vector<std::int32_t> host_cell;
    // Slim lending: cells whose expert moved into a GPU slot (free for a reclaim to reuse).
    std::vector<std::int32_t> slim_free_cells;

    [[nodiscard]] const ExpertBank& bank(int k) const {
        return k == 0 ? banks.gate : k == 1 ? banks.up : banks.down;
    }

    [[nodiscard]] const std::vector<const void*>& device_bank(int k) const {
        const auto& projection = bank(k);
        return projection.device.empty() ? projection.host : projection.device;
    }

    [[nodiscard]] std::byte* slot_base(std::int64_t slot) const {
        if (slot < std::int64_t(base_slots)) {
            return static_cast<std::byte*>(storage.p) + std::size_t(slot) * slot_bytes;
        }
        slot -= base_slots;
        if (slot < std::int64_t(extra_slots)) {
            return static_cast<std::byte*>(extra.p) + std::size_t(slot) * slot_bytes;
        }
        slot -= extra_slots;
        std::size_t k = 0;
        while (k + 1 < lent.size() && slot >= std::int64_t(lent[k].count)) { slot -= lent[k++].count; }
        return lent[k].base + std::size_t(slot) * slot_bytes;
    }

    [[nodiscard]] std::uint32_t lent_end() const {
        std::uint32_t end = lent_first;
        for (const Block& block : lent) { end += block.count; }
        return end;
    }

    [[nodiscard]] std::uint64_t offset(int k) const {
        return k == 0   ? 0
               : k == 1 ? aligned(banks.gate.expert_bytes)
                        : aligned(banks.gate.expert_bytes) + aligned(banks.up.expert_bytes);
    }

    [[nodiscard]] std::size_t experts() const { return slot_of.size(); }

    void point_slot(std::int32_t expert, std::int32_t slot) {
        for (int k = 0; k < 3; ++k) {
            current[k][std::size_t(expert)] = slot_base(slot) + offset(k);
        }
        dirty = true;
    }
    // Names an expert in the device tables: a mapped host expert's device alias, not its CPU address.
    void point_device(std::int32_t expert) {
        for (int k = 0; k < 3; ++k) { current[k][std::size_t(expert)] = device_bank(k)[std::size_t(expert)]; }
        dirty = true;
    }
};

namespace {

// Slots each layer of one rank takes from `bytes` more, given the slots `have` it holds: an even
// share for every layer (the same number of slots each), unless a profile ranks the text layers'
// (layer, expert) pairs: then the last layer when it is the MTP block's keeps the even share, and
// the text layers take the ranked pairs in turn (each layer's `have` best already placed) while a
// slot fits the bytes left, then even shares of what remains.
std::vector<std::uint32_t> share_slots(std::uint64_t bytes, const std::vector<std::uint64_t>& slot_bytes,
                                       const std::vector<std::size_t>& experts,
                                       const std::vector<std::uint32_t>& have,
                                       const std::vector<const std::vector<std::uint64_t>*>& profile,
                                       std::size_t mtp) {
    const std::size_t n = slot_bytes.size();
    std::vector<std::uint32_t> out(n, 0);
    std::uint64_t per_slot = 0;
    for (const auto b : slot_bytes) { per_slot += b; }
    if (n == 0 || per_slot == 0) { return out; }
    const auto room = [&](std::size_t l) {
        return experts[l] > have[l] + out[l] ? experts[l] - have[l] - out[l] : std::size_t(0);
    };
    // Equal per-layer slot quotas: the profile still ranks each layer's own hot experts, but no
    // layer's quota is set by cross-layer profile ranking. V100 n=6 ABBA measured +3.21% (8K) and
    // +2.54% (32K) decode over the previous cross-layer ranking with bit-identical output.
    const bool ranked = false;
    const std::uint64_t even = bytes / per_slot;
    if (!ranked) {
        for (std::size_t l = 0; l < n; ++l) { out[l] = std::uint32_t(std::min<std::uint64_t>(even, room(l))); }
        return out;
    }
    if (mtp < n) {
        out[mtp] = std::uint32_t(std::min<std::uint64_t>(even, room(mtp)));
        bytes -= std::uint64_t(out[mtp]) * slot_bytes[mtp];
    }
    // (count, layer, expert rank within its layer), most routed first.
    std::vector<std::tuple<std::uint64_t, std::size_t, std::size_t>> pairs;
    for (std::size_t l = 0; l < n; ++l) {
        if (l == mtp || profile[l] == nullptr) { continue; }
        std::vector<std::uint64_t> counts = *profile[l];
        std::sort(counts.begin(), counts.end(), std::greater<>());
        for (std::size_t j = have[l]; j < counts.size() && counts[j] > 0; ++j) {
            pairs.emplace_back(counts[j], l, j);
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) > std::get<0>(b);
    });
    for (const auto& [count, l, j] : pairs) {
        if (room(l) == 0 || slot_bytes[l] > bytes) { continue; }
        ++out[l];
        bytes -= slot_bytes[l];
    }
    // What the ranking leaves: one slot a layer in turn.
    for (bool placed = true; placed;) {
        placed = false;
        for (std::size_t l = 0; l < n; ++l) {
            if (l == mtp || room(l) == 0 || slot_bytes[l] > bytes) { continue; }
            ++out[l];
            bytes -= slot_bytes[l];
            placed = true;
        }
    }
    return out;
}

} // namespace

ExpertCache::ExpertCache(DeviceContext& device, std::vector<ExpertCacheLayer> layers,
                         std::span<const std::uint64_t> bytes_by_rank,
                         const std::vector<std::vector<std::uint64_t>>* profile, bool last_is_mtp,
                         ExpertTierOptions tier, bool slim_host)
    : device_(device), slim_(slim_host) {
    const auto slot_bytes_of = [](const ExpertCacheLayer& banks) {
        return aligned(banks.gate.expert_bytes) + aligned(banks.up.expert_bytes) +
               aligned(banks.down.expert_bytes + kTail);
    };
    if (profile != nullptr && profile->size() != layers.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    std::size_t staging_bytes = 0;
    std::vector<std::uint32_t> experts_per_layer, pools;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& banks               = layers[index];
        const std::size_t experts = banks.gate.host.size();
        if (experts == 0 || banks.up.host.size() != experts || banks.down.host.size() != experts) {
            throw std::invalid_argument("expert cache: a layer's banks differ in expert count");
        }
        for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) {
            if (!bank->device.empty() && bank->device.size() != experts) {
                throw std::invalid_argument("expert cache: host and device alias counts differ");
            }
        }
        if (profile != nullptr && (*profile)[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        Layer layer;
        layer.slot_bytes = slot_bytes_of(banks);
        layer.banks      = std::move(banks);
        layer.slot_of.assign(experts, -1);
        layer.pending.assign(experts, 0);
        layer.total.assign(experts, 0);
        layer.recent.assign(experts, 0);
        layer.fresh.assign(experts, 0);
        layer.miss_streak.assign(experts, 0);
        layer.miss_pass.assign(experts, ~std::uint32_t(0));
        layer.host_cell.assign(experts, -1);
        for (int k = 0; k < 3; ++k) { layer.current[k] = layer.device_bank(k); }
        layer.staging = staging_bytes;
        staging_bytes += 3 * experts * sizeof(void*);
        experts_per_layer.push_back(std::uint32_t(experts));
        pools.push_back(std::uint32_t(index));
        layers_.push_back(std::move(layer));
    }
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    for (const auto& [rank, members] : on_rank) {
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<const std::vector<std::uint64_t>*> ranked;
        std::size_t mtp = members.size();
        for (std::size_t i = 0; i < members.size(); ++i) {
            const Layer& layer = layers_[members[i]];
            slot_bytes.push_back(layer.slot_bytes);
            experts.push_back(layer.experts());
            ranked.push_back(profile != nullptr ? &(*profile)[members[i]] : nullptr);
            if (last_is_mtp && members[i] + 1 == layers_.size()) { mtp = i; }
        }
        const std::uint64_t bytes = rank < bytes_by_rank.size() ? bytes_by_rank[rank] : 0;
        const auto counts = share_slots(bytes, slot_bytes, experts,
                                        std::vector<std::uint32_t>(members.size(), 0), ranked, mtp);
        for (std::size_t i = 0; i < members.size(); ++i) {
            Layer& layer = layers_[members[i]];
            layer.slots  = counts[i];
            layer.expert_of.assign(layer.slots, -1);
            for (std::int32_t s = std::int32_t(layer.slots) - 1; s >= 0; --s) { layer.free_slots.push_back(s); }
            if (layer.slots != 0) {
                RankBinding bind(device_, layer.banks.rank);
                layer.storage = DeviceBuffer(std::size_t(layer.slots) * layer.slot_bytes);
                layer.storage.fill(0);
            }
            layer.base_slots = layer.slots;
            stats_.slots += layer.slots;
        }
    }
    staging_ = std::make_unique<PinnedHostBuffer>(std::max<std::size_t>(staging_bytes, 64));
    ExpertTierOptions tier_options = tier;
    if (slim_host) {
        // Slim swaps move both ways over the bus, so a round swaps fewer experts than the fully
        // pinned cache; 16 a round (4 per decode pass) measured close to the static slim decode
        // (80.7 vs 81.9 tok/s) while 64 a round dropped it to 76.4 tok/s.
        tier_options.swaps = 16;
    }
    tier_    = std::make_unique<ExpertTier>(experts_per_layer, pools, tier_options);
    if (last_is_mtp && !layers_.empty()) { mtp_ = layers_.size() - 1; }
    if (profile != nullptr) { profile_ = *profile; }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        tier_->set_free(std::uint32_t(index), layers_[index].slots);
    }
    side_.assign(device_.size(), nullptr);
    evicted_.assign(device_.size(), nullptr);
    uploaded_.assign(device_.size(), nullptr);
    handover_.assign(device_.size(), nullptr);
    holding_.assign(device_.size(), 0);
    spare_.assign(device_.size(), {});
    for (const auto& [rank, members] : on_rank) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaStreamCreateWithFlags(&side_[rank], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&evicted_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&uploaded_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&handover_[rank], cudaEventDisableTiming));
    }
}

ExpertCache::~ExpertCache() {
    for (std::size_t r = 0; r < side_.size(); ++r) {
        if (side_[r] == nullptr) { continue; }
        RankBinding bind(device_, r);
        ninfer::wait_for_stream(side_[r]);
        cudaStreamDestroy(side_[r]);
        cudaEventDestroy(evicted_[r]);
        cudaEventDestroy(uploaded_[r]);
        cudaEventDestroy(handover_[r]);
    }
    for (const auto& copy : copies_) {
        auto& spare = spare_[layers_[copy.layer].banks.rank];
        if (copy.done != nullptr && std::find(spare.begin(), spare.end(), copy.done) == spare.end()) {
            spare.push_back(copy.done);
        }
    }
    for (const auto& entry : slim_d2h_) {
        spare_[layers_[entry.layer].banks.rank].push_back(entry.done);
    }
    for (std::size_t r = 0; r < spare_.size(); ++r) {
        if (spare_[r].empty()) { continue; }
        RankBinding bind(device_, r);
        for (auto event : spare_[r]) { cudaEventDestroy(event); }
    }
}

cudaEvent_t ExpertCache::take_event(std::size_t rank) {
    auto& spare = spare_[rank];
    if (!spare.empty()) {
        const cudaEvent_t event = spare.back();
        spare.pop_back();
        return event;
    }
    RankBinding bind(device_, rank);
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

void ExpertCache::observe(std::size_t index, std::span<const std::int32_t> ids, bool learn) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    for (const std::int32_t id : ids) {
        if (id < 0 || std::size_t(id) >= layer.experts()) { continue; }
        ++layer.total[std::size_t(id)];
        if (learn) { ++layer.recent[std::size_t(id)]; }
        ++stats_.routes;
        const bool hit = layer.slot_of[std::size_t(id)] >= 0 &&
                         !layer.pending[std::size_t(id)] && !layer.fresh[std::size_t(id)];
        if (hit) {
            ++stats_.hits;
            layer.miss_streak[std::size_t(id)] = 0;
        } else if (learn) {
            if (layer.miss_pass[std::size_t(id)] != slim_pass_) {
                if (layer.miss_streak[std::size_t(id)] < 16) {
                    ++layer.miss_streak[std::size_t(id)];
                }
                layer.miss_pass[std::size_t(id)] = slim_pass_;
            }
        }
    }
    if (learn) { tier_->route(index, ids); }
    std::fill(layer.fresh.begin(), layer.fresh.end(), 0);
}

void ExpertCache::upload(Layer& layer, cudaStream_t stream) {
    auto* staging           = static_cast<std::byte*>(staging_->data());
    const std::size_t bytes = layer.experts() * sizeof(void*);
    for (int k = 0; k < 3; ++k) {
        std::byte* mirror = staging + layer.staging + std::size_t(k) * bytes;
        std::memcpy(mirror, layer.current[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(layer.bank(k).table, mirror, bytes, cudaMemcpyHostToDevice, stream));
    }
    layer.dirty = false;
}

void ExpertCache::land() {
    std::vector<std::pair<cudaEvent_t, std::size_t>> landed; // with the rank it was made on
    for (auto it = copies_.begin(); it != copies_.end();) {
        const cudaError_t status = cudaEventQuery(it->done);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }
        CUDA_CHECK(status);
        Layer& layer = layers_[it->layer];
        layer.pending[std::size_t(it->expert)] = 0;
        layer.point_slot(it->expert, it->slot);
        tier_->set(it->layer, it->expert, ExpertTier::State::Held);
        if (it->release_cell >= 0) {
            const std::size_t e = std::size_t(it->expert);
            for (ExpertBank* bank : {&layer.banks.gate, &layer.banks.up, &layer.banks.down}) {
                bank->host[e]   = nullptr;
                bank->device[e] = nullptr;
            }
            layer.host_cell[e] = -1;
            layer.slim_free_cells.push_back(it->release_cell);
        }
        const std::pair<cudaEvent_t, std::size_t> event{it->done, layer.banks.rank};
        if (std::find(landed.begin(), landed.end(), event) == landed.end()) { landed.push_back(event); }
        it = copies_.erase(it);
    }
    for (const auto& [event, rank] : landed) {
        const bool used = std::any_of(copies_.begin(), copies_.end(),
                                      [&](const Copy& copy) { return copy.done == event; });
        if (!used) { spare_[rank].push_back(event); }
    }
}

void ExpertCache::adapt_slim() {
    // Copies a give_back started into the lent slots land first.
    land();
    finalize_slim_d2h();
    // The mutex is held by adapt(). A round's swaps are carried out an even share per decode
    // pass.
    auto round = tier_->end_pass();
    if (!round.empty()) {
        // Route drift / repeated misses only: a candidate enters a slim swap round only when it
        // was routed missing in at least two distinct decode passes, and the tier's predicted
        // gain already clears its ratio + min_gain threshold. Stable routes do not swap.
        std::vector<ExpertTier::Swap> kept;
        kept.reserve(round.size());
        const float min_gain = tier_->options().min_gain;
        for (const auto& swap : round) {
            if (swap.in < 0 || swap.gain < min_gain) { continue; }
            const Layer& layer = layers_.at(swap.layer);
            if (std::size_t(swap.in) >= layer.miss_streak.size() ||
                layer.miss_streak[std::size_t(swap.in)] < 2) {
                continue;
            }
            kept.push_back(swap);
        }
        if (!kept.empty()) { queued_ = std::move(kept); }
    }
    const std::uint32_t every = std::max<std::uint32_t>(tier_->options().every, 1);
    const std::size_t share   = (std::size_t(tier_->options().swaps) + every - 1) / every;
    const std::size_t take    = std::min(share, queued_.size());
    std::vector<ExpertTier::Swap> swaps(queued_.begin(), queued_.begin() + std::ptrdiff_t(take));
    queued_.erase(queued_.begin(), queued_.begin() + std::ptrdiff_t(take));
    // Even with no new swaps, land()'s newly landed candidates may have dirtied tables to upload.
    perform_slim_swaps(std::move(swaps));
    ++slim_pass_;
}

void ExpertCache::finalize_slim_d2h() {
    for (auto it = slim_d2h_.begin(); it != slim_d2h_.end();) {
        const cudaError_t status = cudaEventQuery(it->done);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }
        CUDA_CHECK(status);
        const std::size_t layer_index = it->layer;
        Layer& layer                  = layers_.at(layer_index);
        const std::size_t rank        = layer.banks.rank;
        RankBinding bind(device_, rank);
        const std::int32_t incoming = it->incoming, victim = it->victim;
        const std::int32_t slot = it->slot, spare_cell = it->spare_cell;
        const std::size_t e_in = std::size_t(incoming), e_v = std::size_t(victim);
        if (layer.slot_of[e_v] != slot || layer.expert_of[std::size_t(slot)] != victim ||
            layer.slot_of[e_in] >= 0 || layer.host_cell[e_in] < 0) {
            // The victim or incoming changed while the background D2H was in flight: return the
            // untouched spare to the layer and drop this plan.
            layer.slim_free_cells.push_back(spare_cell);
            spare_[rank].push_back(it->done);
            it = slim_d2h_.erase(it);
            continue;
        }
        ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up, &layer.banks.down};
        const std::uint64_t offsets[3] = {layer.offset(0), layer.offset(1), layer.offset(2)};
        const std::size_t cell = std::size_t(layer.host_cell[e_in]);
        std::byte* const cell_base = layer.host_pages->data() + cell * layer.host_stride;
        std::byte* const spare_base =
            layer.host_pages->data() + std::size_t(spare_cell) * layer.host_stride;
        const std::byte* const alias = layer.host_pages->device_alias(
            std::size_t(spare_cell) * layer.host_stride, layer.host_stride);
        // The victim's bytes are already in the spare: it leaves the slot now and its table
        // entry points at the spare for the next pass.
        for (int k = 0; k < 3; ++k) {
            banks[k]->host[e_v]   = spare_base + offsets[k];
            banks[k]->device[e_v] = alias + offsets[k];
        }
        layer.host_cell[e_v]             = spare_cell;
        layer.slot_of[e_v]               = -1;
        layer.point_device(victim);
        tier_->set(layer_index, victim, ExpertTier::State::Out);
        // The incoming expert takes the slot asynchronously; it keeps its own host cell until
        // the H2D copy lands, and releases that cell back to the spare pool on landing.
        layer.expert_of[std::size_t(slot)] = incoming;
        layer.slot_of[e_in]                = slot;
        layer.pending[e_in]                = 1;
        tier_->set(layer_index, incoming, ExpertTier::State::Pending);
        const cudaStream_t side = side_[rank];
        CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(slot), cell_base,
                                   std::size_t(layer.slot_bytes), cudaMemcpyHostToDevice, side));
        const cudaEvent_t done = take_event(rank);
        CUDA_CHECK(cudaEventRecord(done, side));
        copies_.push_back({layer_index, incoming, slot, done, static_cast<std::int32_t>(cell)});
        stats_.copied_bytes += std::uint64_t(layer.slot_bytes);
        ++stats_.admitted;
        spare_[rank].push_back(it->done);
        it = slim_d2h_.erase(it);
    }
}

void ExpertCache::perform_slim_swaps(std::vector<ExpertTier::Swap> swaps) {
    const auto debug_start = std::chrono::steady_clock::now();
    const std::size_t requested_swaps = swaps.size();
    std::vector<unsigned char> changed(layers_.size(), 0);
    std::size_t skip_in_cached = 0, skip_in_nocell = 0, skip_badslot = 0, done_durable = 0,
                done_backed = 0, done_free = 0;
    struct Started {
        std::size_t layer  = 0;
        std::int32_t expert = -1;
        std::int32_t slot   = -1;
    };
    std::vector<Started> started;
    for (const auto& swap : swaps) {
        Layer& layer = layers_.at(swap.layer);
        bool layer_pending = false;
        for (const auto& entry : slim_d2h_) {
            if (entry.layer == swap.layer) { layer_pending = true; break; }
        }
        if (layer_pending) {
            ++skip_badslot;
            continue;
        }
        const std::int32_t incoming = swap.in;
        if (incoming < 0 || std::size_t(incoming) >= layer.experts()) { continue; }
        if (layer.slot_of[std::size_t(incoming)] >= 0 || layer.pending[std::size_t(incoming)]) {
            ++skip_in_cached;
            continue;
        }
        if (layer.host_cell[std::size_t(incoming)] < 0 ||
            layer.bank(0).host[std::size_t(incoming)] == nullptr) {
            ++skip_in_nocell;
            continue;
        }
        const std::size_t rank = layer.banks.rank;
        RankBinding bind(device_, rank);
        ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up, &layer.banks.down};
        const std::uint64_t offsets[3] = {layer.offset(0), layer.offset(1), layer.offset(2)};
        const std::size_t cell          = std::size_t(layer.host_cell[std::size_t(incoming)]);
        std::byte* const cell_base = layer.host_pages->data() + cell * layer.host_stride;
        if (swap.out >= 0) {
            if (swap.out_layer != swap.layer) { continue; }
            const std::int32_t victim = swap.out;
            const std::int32_t slot   = layer.slot_of[std::size_t(victim)];
            if (slot < 0 || std::size_t(slot) >= layer.slots ||
                layer.pending[std::size_t(victim)] || layer.expert_of[std::size_t(slot)] != victim) {
                ++skip_badslot;
                continue;
            }
            if (layer.host_cell[std::size_t(victim)] >= 0) {
                // The victim already has its own pinned cell (a lent slot's expert, or one that
                // was host-backed before): it leaves the table now and the incoming copy takes
                // its slot asynchronously on the side stream. The incoming keeps its host cell,
                // so the table still names valid bytes until the copy lands and reclaim has no
                // write-back to do.
                const cudaStream_t side = side_[rank];
                layer.slot_of[std::size_t(victim)] = -1;
                layer.point_device(victim);
                layer.slot_of[std::size_t(incoming)] = slot;
                layer.expert_of[std::size_t(slot)]  = incoming;
                layer.pending[std::size_t(incoming)] = 1;
                tier_->set(swap.layer, victim, ExpertTier::State::Out);
                tier_->set(swap.layer, incoming, ExpertTier::State::Pending);
                CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(slot), cell_base,
                                           std::size_t(layer.slot_bytes), cudaMemcpyHostToDevice,
                                           side));
                started.push_back({swap.layer, incoming, slot});
                changed[swap.layer] = 1;
                stats_.copied_bytes += std::uint64_t(layer.slot_bytes);
                ++stats_.admitted;
                ++done_backed;
                continue;
            }
            if (layer.lent_first != 0 && std::size_t(slot) >= layer.lent_first) {
                ++skip_badslot;
                continue;
            }
            if (layer.slim_free_cells.empty()) {
                ++skip_in_nocell;
                continue;
            }
            // A durable victim without a host cell: start its D2H into the layer's pinned spare on
            // the side stream now, so the copy overlaps the next forward while the victim still
            // serves from its slot. finalize_slim_d2h() completes the two-step swap on a later
            // adapt once this copy has landed (victim -> spare home, incoming H2D -> slot;
            // the incoming cell is released back as spare when that H2D lands).
            const std::int32_t spare_cell = layer.slim_free_cells.back();
            layer.slim_free_cells.pop_back();
            const cudaStream_t side = side_[rank];
            std::byte* const spare_base =
                layer.host_pages->data() + std::size_t(spare_cell) * layer.host_stride;
            CUDA_CHECK(cudaMemcpyAsync(spare_base, layer.slot_base(slot),
                                       std::size_t(layer.slot_bytes), cudaMemcpyDeviceToHost,
                                       side));
            const cudaEvent_t done = take_event(rank);
            CUDA_CHECK(cudaEventRecord(done, side));
            slim_d2h_.push_back({swap.layer, incoming, victim, slot, spare_cell, done});
            ++done_durable;
            (void)banks;
            (void)offsets;
        } else {
            // A free slot: the incoming expert's host cell feeds a one-way H2D copy on the side
            // stream. Its host entry stays valid (the cell is kept) and the table only moves to
            // the slot when the copy lands, so the next pass never waits on this transfer.
            if (layer.free_slots.empty()) { continue; }
            const std::int32_t slot = layer.free_slots.back();
            layer.free_slots.pop_back();
            const cudaStream_t side = side_[rank];
            layer.slot_of[std::size_t(incoming)] = slot;
            layer.expert_of[std::size_t(slot)]   = incoming;
            layer.pending[std::size_t(incoming)] = 1;
            tier_->set(swap.layer, incoming, ExpertTier::State::Pending);
            tier_->set_free(std::uint32_t(swap.layer),
                            std::uint32_t(layer.free_slots.size()));
            CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(slot), cell_base,
                                       std::size_t(layer.slot_bytes), cudaMemcpyHostToDevice,
                                       side));
            started.push_back({swap.layer, incoming, slot});
            stats_.copied_bytes += std::uint64_t(layer.slot_bytes);
            ++stats_.admitted;
            ++done_free;
            (void)banks;
            (void)offsets;
        }
    }
    // Victim removals and previously landed candidates change host mirrors only; put them up on
    // each compute stream before the next pass (the stream order is the wait). Pending H2D copies
    // run concurrently on the side stream and land through the next adapt().
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (!layer.dirty) { continue; }
        RankBinding bind(device_, layer.banks.rank);
        upload(layer, layer.banks.stream);
        layer.dirty = false;
    }
    std::map<std::size_t, cudaEvent_t> done_events;
    for (const Started& item : started) {
        Layer& layer           = layers_[item.layer];
        const std::size_t rank = layer.banks.rank;
        if (done_events.count(rank) == 0) { done_events[rank] = take_event(rank); }
        copies_.push_back({item.layer, item.expert, item.slot, done_events[rank]});
    }
    for (const auto& [rank, event] : done_events) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(event, side_[rank]));
    }
    (void)changed;
    if (std::getenv("NINFER_SLIM_DEBUG") != nullptr) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - debug_start)
                              .count();
        std::fprintf(stderr,
                     "SLIM_SWAP requested=%zu durable=%zu backed=%zu free=%zu async=%zu "
                     "skip_cached=%zu skip_nocell=%zu skip_badslot=%zu ms=%.2f "
                     "routes=%llu hits=%llu slots=%u\n",
                     requested_swaps, done_durable, done_backed, done_free, started.size(),
                     skip_in_cached, skip_in_nocell, skip_badslot, ms,
                     static_cast<unsigned long long>(stats_.routes),
                     static_cast<unsigned long long>(stats_.hits), stats_.slots);
    }
}

void ExpertCache::adapt() {
    std::lock_guard lock(mutex_);
    // Slim host placement swaps through the pinned host pool and the device exchange buffer.
    if (slim_) {
        adapt_slim();
        return;
    }
    // Candidates whose copies have landed: their entries move to their slots.
    land();
    // A round's swaps start over the passes until the next round, an even share each pass: a
    // whole round at once would hold the bus past the draft and delay the next pass's misses. A
    // started swap's victim leaves the tables now, its candidate's copy starts once it has.
    auto round = tier_->end_pass();
    if (!round.empty()) { queued_ = std::move(round); }
    const std::uint32_t every = std::max<std::uint32_t>(tier_->options().every, 1);
    const std::size_t share   = (std::size_t(tier_->options().swaps) + every - 1) / every;
    const std::size_t take    = std::min(share, queued_.size());
    const std::vector<ExpertTier::Swap> swaps(queued_.begin(),
                                              queued_.begin() + std::ptrdiff_t(take));
    queued_.erase(queued_.begin(), queued_.begin() + std::ptrdiff_t(take));
    std::vector<Copy> started;
    for (const auto& swap : swaps) {
        Layer& layer = layers_[swap.layer];
        // The misses may have admitted the candidate or taken the victim since the round.
        if (layer.slot_of[std::size_t(swap.in)] >= 0) { continue; }
        std::int32_t slot = -1;
        if (swap.out >= 0) {
            slot = layer.slot_of[std::size_t(swap.out)];
            if (slot < 0 || layer.pending[std::size_t(swap.out)]) { continue; }
            layer.slot_of[std::size_t(swap.out)] = -1;
            layer.point_device(swap.out);
            tier_->set(swap.layer, swap.out, ExpertTier::State::Out);
        } else {
            if (layer.free_slots.empty()) { continue; }
            slot = layer.free_slots.back();
            layer.free_slots.pop_back();
        }
        layer.expert_of[std::size_t(slot)]  = swap.in;
        layer.slot_of[std::size_t(swap.in)] = slot;
        layer.pending[std::size_t(swap.in)] = 1;
        tier_->set(swap.layer, swap.in, ExpertTier::State::Pending);
        started.push_back({swap.layer, swap.in, slot, nullptr});
    }
    // adapt runs once the last pass has ended, and the draft that may still run reads only the MTP
    // block's tables and slots. So the text layers' tables go up on the side stream at once, ahead
    // of its copies, and the compute stream waits for them before the next pass; the MTP block's
    // follow the draft on the compute stream.
    std::map<std::size_t, cudaStream_t> side_tables;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (!layer.dirty) { continue; }
        const std::size_t rank = layer.banks.rank;
        RankBinding bind(device_, rank);
        if (index == mtp_) {
            upload(layer, layer.banks.stream);
        } else {
            upload(layer, side_[rank]);
            side_tables[rank] = layer.banks.stream;
        }
    }
    for (const auto& [rank, compute] : side_tables) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(uploaded_[rank], side_[rank]));
        CUDA_CHECK(cudaStreamWaitEvent(compute, uploaded_[rank], 0));
    }
    // A text layer's candidates are copied right after: no kernel reads a text victim's slot
    // before the next pass, which reads its entries on the host. The MTP block's candidates wait
    // until the compute stream is done with its victims.
    std::map<std::size_t, cudaEvent_t> round_done;
    std::map<std::size_t, bool> after_draft;
    for (const bool mtp : {false, true}) {
        for (auto copy : started) {
            if ((copy.layer == mtp_) != mtp) { continue; }
            Layer& layer           = layers_[copy.layer];
            const std::size_t rank = layer.banks.rank;
            RankBinding bind(device_, rank);
            if (round_done.count(rank) == 0) { round_done[rank] = take_event(rank); }
            if (mtp && !after_draft[rank]) {
                CUDA_CHECK(cudaEventRecord(evicted_[rank], layer.banks.stream));
                CUDA_CHECK(cudaStreamWaitEvent(side_[rank], evicted_[rank], 0));
                after_draft[rank] = true;
            }
            for (int k = 0; k < 3; ++k) {
                const ExpertBank& bank = layer.bank(k);
                CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(copy.slot) + layer.offset(k),
                                           bank.host[std::size_t(copy.expert)],
                                           std::size_t(bank.expert_bytes), cudaMemcpyHostToDevice,
                                           side_[rank]));
                stats_.copied_bytes += std::uint64_t(bank.expert_bytes);
            }
            ++stats_.admitted;
            copy.done = round_done[rank];
            copies_.push_back(copy);
        }
    }
    for (const auto& [rank, done] : round_done) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(done, side_[rank]));
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        tier_->set_free(std::uint32_t(index), std::uint32_t(layers_[index].free_slots.size()));
    }
}

void ExpertCache::seed(const std::vector<std::vector<std::uint64_t>>& counts) {
    std::lock_guard lock(mutex_);
    if (slim_) { throw std::logic_error("expert cache: slim host placement uses seed_slim"); }
    if (counts.size() != layers_.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer              = layers_[index];
        const std::size_t experts = layer.experts();
        if (counts[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return counts[index][std::size_t(a)] > counts[index][std::size_t(b)];
        });
        RankBinding bind(device_, layer.banks.rank);
        for (const std::int32_t expert : order) {
            if (layer.free_slots.empty() || counts[index][std::size_t(expert)] == 0) { break; }
            if (layer.slot_of[std::size_t(expert)] >= 0) { continue; }
            const std::int32_t slot = layer.free_slots.back();
            layer.free_slots.pop_back();
            for (int k = 0; k < 3; ++k) {
                const ExpertBank& bank = layer.bank(k);
                const cudaError_t copy_error = cudaMemcpyAsync(
                    layer.slot_base(slot) + layer.offset(k), bank.host[std::size_t(expert)],
                    std::size_t(bank.expert_bytes), cudaMemcpyHostToDevice, layer.banks.stream);
                if (copy_error != cudaSuccess) {
                    std::fprintf(stderr,
                                 "expert cache seed copy failed: layer=%zu expert=%d slot=%d k=%d "
                                 "src=%p dst=%p bytes=%lld stream=%p free=%zu error=%s\n",
                                 index, static_cast<int>(expert), static_cast<int>(slot), k,
                                 bank.host[std::size_t(expert)],
                                 static_cast<void*>(layer.slot_base(slot) + layer.offset(k)),
                                 static_cast<long long>(bank.expert_bytes),
                                 static_cast<void*>(layer.banks.stream), layer.free_slots.size(),
                                 cudaGetErrorString(copy_error));
                    cudaPointerAttributes attrs{};
                    const cudaError_t attr_error =
                        cudaPointerGetAttributes(&attrs, bank.host[std::size_t(expert)]);
                    std::fprintf(stderr, "  src attributes error=%s type=%d dev=%d devicePtr=%p hostPtr=%p\n",
                                 cudaGetErrorString(attr_error), static_cast<int>(attrs.type),
                                 attrs.device, attrs.devicePointer, attrs.hostPointer);
                    (void)cudaGetLastError();
                    CUDA_CHECK(copy_error);
                }
                stats_.copied_bytes += std::uint64_t(bank.expert_bytes);
            }
            layer.slot_of[std::size_t(expert)] = slot;
            layer.expert_of[std::size_t(slot)] = expert;
            layer.point_slot(expert, slot);
            tier_->set(index, expert, ExpertTier::State::Held);
            ++stats_.admitted;
        }
        if (layer.dirty) { upload(layer, layer.banks.stream); }
        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
}

void ExpertCache::seed_slim(const std::vector<std::vector<std::uint64_t>>& counts,
                            std::span<const SlimExpertSource> sources,
                            const std::vector<std::filesystem::path>& files) {
    std::lock_guard lock(mutex_);
    if (!slim_) { throw std::logic_error("expert cache: seed_slim needs slim host placement"); }
    if (counts.size() != layers_.size() || sources.size() != layers_.size()) {
        throw std::invalid_argument("expert cache: the slim profile describes other layers");
    }
    const auto steady = [] { return std::chrono::steady_clock::now(); };
    const auto elapsed = [](std::chrono::steady_clock::time_point since) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
    };
    if (!layers_.empty() && layers_.front().host_pages == nullptr) {
        // First seed: read all cold experts into their host cells in parallel and seed every hot
        // expert into its slot in batches through one pinned staging block.
        struct LayerSeed {
            std::vector<std::int32_t> order;
            std::size_t hot = 0;
        };
        const auto started = steady();
        std::vector<LayerSeed> seeds(layers_.size());
        std::vector<ExpertReadTask> cold_tasks;
        std::size_t max_slot_bytes = 0;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            Layer& layer = layers_[index];
            const std::size_t experts = layer.experts();
            if (counts[index].size() != experts || sources[index].gate.size() != experts ||
                sources[index].up.size() != experts || sources[index].down.size() != experts) {
                throw std::invalid_argument("expert cache: the slim profile's bank width differs");
            }
            ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up, &layer.banks.down};
            const std::span<const ExpertLocation> locations[3] = {sources[index].gate,
                                                                  sources[index].up,
                                                                  sources[index].down};
            const std::uint64_t offsets[3] = {layer.offset(0), layer.offset(1), layer.offset(2)};
            for (int k = 0; k < 3; ++k) {
                if (banks[k]->host.size() != experts) {
                    throw std::logic_error("expert cache: slim bank width differs from its slots");
                }
                if (banks[k]->device.empty()) { banks[k]->device.assign(experts, nullptr); }
            }
            std::vector<std::int32_t> order(experts);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
                return counts[index][std::size_t(a)] > counts[index][std::size_t(b)];
            });
            std::size_t hot = 0;
            while (hot < order.size() && hot < layer.free_slots.size() &&
                   counts[index][std::size_t(order[hot])] != 0) {
                ++hot;
            }
            const std::size_t cells  = experts - hot;
            const std::size_t page   = host_page_bytes();
            const std::size_t stride = (std::size_t(layer.slot_bytes) + page - 1) / page * page;
            layer.host_stride = stride;
            layer.host_cell.assign(experts, -1);
            // One extra pinned spare cell per layer: a two-step swap sends a durable victim here
            // and the incoming's former cell becomes the next spare, so no D2D exchange is needed.
            layer.slim_free_cells.assign(1, static_cast<std::int32_t>(cells));
            layer.host_pages = std::make_unique<HostPages>((cells + 1) * stride);
            max_slot_bytes = std::max(max_slot_bytes, std::size_t(layer.slot_bytes));
            for (std::size_t cell = 0; cell < cells; ++cell) {
                const std::int32_t expert = order[experts - 1 - cell];
                layer.host_cell[std::size_t(expert)] = static_cast<std::int32_t>(cell);
                std::byte* const target = layer.host_pages->data() + cell * stride;
                for (int k = 0; k < 3; ++k) {
                    if (std::uint64_t(locations[k][std::size_t(expert)].bytes) !=
                        std::uint64_t(banks[k]->expert_bytes)) {
                        throw std::invalid_argument("expert cache: slim expert size differs");
                    }
                    banks[k]->host[std::size_t(expert)] = target + offsets[k];
                    cold_tasks.push_back({&locations[k][std::size_t(expert)], target + offsets[k]});
                }
            }
            seeds[index] = LayerSeed{std::move(order), hot};
        }
        read_expert_tasks(files, cold_tasks);
        const double cold_seconds = elapsed(started);
        std::size_t batch_max = 1;
        for (const auto& seed : seeds) { batch_max = std::max(batch_max, seed.hot); }
        std::uint64_t host_bytes = 0, host_cells = 0;
        for (const Layer& layer : layers_) {
            host_bytes += layer.host_pages ? layer.host_pages->size() : 0;
            for (const std::int32_t cell : layer.host_cell) {
                if (cell >= 0) { ++host_cells; }
            }
        }
        PinnedHostBuffer staging(batch_max * max_slot_bytes);
        double pin_seconds = 0, hot_read_seconds = 0, hot_copy_seconds = 0;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            Layer& layer = layers_[index];
            const std::size_t experts = layer.experts();
            ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up, &layer.banks.down};
            const std::span<const ExpertLocation> locations[3] = {sources[index].gate,
                                                                  sources[index].up,
                                                                  sources[index].down};
            const std::uint64_t offsets[3] = {layer.offset(0), layer.offset(1), layer.offset(2)};
            const std::size_t slot_bytes = std::size_t(layer.slot_bytes);
            const std::size_t stride = layer.host_stride;
            auto phase = steady();
            layer.host_pages->pin(/*device_mapped=*/true);
            pin_seconds += elapsed(phase);
            for (std::size_t expert = 0; expert < experts; ++expert) {
                const std::int32_t cell = layer.host_cell[expert];
                if (cell < 0) { continue; }
                const std::byte* const alias = layer.host_pages->device_alias(
                    std::size_t(cell) * stride, stride);
                for (int k = 0; k < 3; ++k) {
                    banks[k]->device[expert] = alias + offsets[k];
                    layer.current[k][expert]  = alias + offsets[k];
                }
            }
            RankBinding bind(device_, layer.banks.rank);
            for (std::size_t done = 0; done < seeds[index].hot; done += batch_max) {
                const std::size_t batch = std::min(batch_max, seeds[index].hot - done);
                std::memset(staging.data(), 0, batch * slot_bytes);
                std::vector<ExpertReadTask> batch_tasks;
                batch_tasks.reserve(batch * 3);
                for (std::size_t i = 0; i < batch; ++i) {
                    const std::int32_t expert = seeds[index].order[done + i];
                    std::byte* const target =
                        static_cast<std::byte*>(staging.data()) + i * slot_bytes;
                    for (int k = 0; k < 3; ++k) {
                        batch_tasks.push_back(
                            {&locations[k][std::size_t(expert)], target + offsets[k]});
                    }
                }
                phase = steady();
                read_expert_tasks(files, batch_tasks);
                hot_read_seconds += elapsed(phase);
                phase = steady();
                for (std::size_t i = 0; i < batch; ++i) {
                    const std::int32_t expert = seeds[index].order[done + i];
                    const std::int32_t slot   = layer.free_slots.back();
                    layer.free_slots.pop_back();
                    CUDA_CHECK(cudaMemcpyAsync(
                        layer.slot_base(slot),
                        static_cast<std::byte*>(staging.data()) + i * slot_bytes, slot_bytes,
                        cudaMemcpyHostToDevice, layer.banks.stream));
                    for (int k = 0; k < 3; ++k) {
                        stats_.copied_bytes += std::uint64_t(banks[k]->expert_bytes);
                    }
                    layer.slot_of[std::size_t(expert)] = slot;
                    layer.expert_of[std::size_t(slot)] = expert;
                    layer.point_slot(expert, slot);
                    tier_->set(index, expert, ExpertTier::State::Held);
                    ++stats_.admitted;
                }
                CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
                hot_copy_seconds += elapsed(phase);
            }
            if (layer.dirty) { upload(layer, layer.banks.stream); }
            CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
        if (std::getenv("NINFER_SLIM_DEBUG") != nullptr) {
            std::fprintf(stderr,
                         "SLIM_SEED first slots=%u host_cells=%llu host_pages=%.1f MiB "
                         "cold=%.2fs pin=%.2fs hot_read=%.2fs hot_copy=%.2fs\n",
                         stats_.slots, static_cast<unsigned long long>(host_cells),
                         double(host_bytes) / (1024.0 * 1024.0), cold_seconds, pin_seconds,
                         hot_read_seconds, hot_copy_seconds);
        }
        return;
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        const std::size_t experts = layer.experts();
        if (counts[index].size() != experts || sources[index].gate.size() != experts ||
            sources[index].up.size() != experts || sources[index].down.size() != experts) {
            throw std::invalid_argument("expert cache: the slim profile's bank width differs");
        }
        ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up, &layer.banks.down};
        const std::span<const ExpertLocation> locations[3] = {sources[index].gate,
                                                              sources[index].up,
                                                              sources[index].down};
        const std::uint64_t offsets[3] = {layer.offset(0), layer.offset(1), layer.offset(2)};
        for (int k = 0; k < 3; ++k) {
            if (banks[k]->host.size() != experts) {
                throw std::logic_error("expert cache: slim bank width differs from its slots");
            }
            if (banks[k]->device.empty()) { banks[k]->device.assign(experts, nullptr); }
        }
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return counts[index][std::size_t(a)] > counts[index][std::size_t(b)];
        });
        RankBinding bind(device_, layer.banks.rank);
        // A later seed (after grow): the next experts of the profile leave their host cells for
        // the new slots, and those tail cells go back to the host.
        std::vector<std::int32_t> freed;
        for (const std::int32_t expert : order) {
            if (layer.free_slots.empty()) { break; }
            if (counts[index][std::size_t(expert)] == 0) { break; }
            if (layer.slot_of[std::size_t(expert)] >= 0) { continue; }
            if (layer.host_cell[std::size_t(expert)] < 0) {
                throw std::logic_error("expert cache: a slim candidate has no host cell");
            }
            const std::int32_t slot = layer.free_slots.back();
            layer.free_slots.pop_back();
            for (int k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(slot) + layer.offset(k),
                                           banks[k]->host[std::size_t(expert)],
                                           std::size_t(banks[k]->expert_bytes),
                                           cudaMemcpyHostToDevice, layer.banks.stream));
                stats_.copied_bytes += std::uint64_t(banks[k]->expert_bytes);
            }
            layer.slot_of[std::size_t(expert)] = slot;
            layer.expert_of[std::size_t(slot)] = expert;
            layer.point_slot(expert, slot);
            tier_->set(index, expert, ExpertTier::State::Held);
            ++stats_.admitted;
            freed.push_back(expert);
        }
        if (!freed.empty()) {
            CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
            std::size_t old_cells = 0;
            for (const std::int32_t cell : layer.host_cell) {
                if (cell >= 0) { old_cells = std::max(old_cells, std::size_t(cell) + 1); }
            }
            for (std::size_t t = 0; t < freed.size(); ++t) {
                const std::int32_t expert = freed[t];
                if (layer.host_cell[std::size_t(expert)] !=
                    static_cast<std::int32_t>(old_cells - 1 - t)) {
                    throw std::logic_error("expert cache: a slim candidate left out of tail order");
                }
            }
            for (const std::int32_t expert : freed) {
                layer.host_cell[std::size_t(expert)] = -1;
                for (int k = 0; k < 3; ++k) {
                    banks[k]->host[std::size_t(expert)]   = nullptr;
                    banks[k]->device[std::size_t(expert)] = nullptr;
                }
            }
            const std::size_t new_cells = old_cells - freed.size();
            layer.host_pages->shrink_tail((new_cells + 1) * layer.host_stride);
            layer.slim_free_cells.assign(1, static_cast<std::int32_t>(new_cells));
            for (std::size_t expert = 0; expert < experts; ++expert) {
                const std::int32_t cell = layer.host_cell[expert];
                if (cell < 0) { continue; }
                const std::byte* const alias = layer.host_pages->device_alias(
                    std::size_t(cell) * layer.host_stride, layer.host_stride);
                for (int k = 0; k < 3; ++k) {
                    banks[k]->device[expert] = alias + offsets[k];
                    if (layer.slot_of[expert] < 0) { layer.current[k][expert] = alias + offsets[k]; }
                }
            }
            layer.dirty = true;
            upload(layer, layer.banks.stream);
            CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        }
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
    if (std::getenv("NINFER_SLIM_DEBUG") != nullptr) {
        std::uint64_t host_bytes = 0, host_cells = 0;
        for (const Layer& layer : layers_) {
            host_bytes += layer.host_pages ? layer.host_pages->size() : 0;
            for (const std::int32_t cell : layer.host_cell) {
                if (cell >= 0) { ++host_cells; }
            }
        }
        std::fprintf(stderr,
                     "SLIM_SEED subsequent slots=%u host_cells=%llu host_pages=%.1f MiB\n",
                     stats_.slots, static_cast<unsigned long long>(host_cells),
                     double(host_bytes) / (1024.0 * 1024.0));
    }
}

std::array<ExpertCacheHostEntries, 3> ExpertCache::host_entries(std::size_t index) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    return {{{layer.banks.gate.host, layer.banks.gate.device},
             {layer.banks.up.host, layer.banks.up.device},
             {layer.banks.down.host, layer.banks.down.device}}};
}

void ExpertCache::refresh_profile(const std::vector<std::vector<std::uint64_t>>& counts) {
    std::lock_guard lock(mutex_);
    if (slim_) { return; }
    if (counts.size() != layers_.size()) {
        throw std::invalid_argument("expert cache: the refreshed profile describes other layers");
    }
    land();
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        if (counts[index].size() != layers_[index].experts()) {
            throw std::invalid_argument("expert cache: the refreshed profile's bank width differs");
        }
        // 8 pairs a decode pass gives the tier's steady sum ~640 for every layer; the profile's
        // relative ordering and the settle ratio preserve the hot set.
        tier_->seed(index, counts[index], 8.0F);
    }
    const auto swaps = tier_->settle();
    for (const auto& swap : swaps) {
        Layer& layer = layers_[swap.layer];
        const std::size_t expert = std::size_t(swap.in);
        if (layer.slot_of[expert] >= 0 || layer.pending[expert]) { continue; }
        std::int32_t slot = -1;
        if (swap.out >= 0) {
            const std::size_t victim = std::size_t(swap.out);
            slot = layer.slot_of[victim];
            if (slot < 0 || layer.pending[victim]) { continue; }
            layer.slot_of[victim] = -1;
            layer.point_device(swap.out);
            tier_->set(swap.layer, swap.out, ExpertTier::State::Out);
        } else {
            if (layer.free_slots.empty()) { continue; }
            slot = layer.free_slots.back();
            layer.free_slots.pop_back();
            tier_->set_free(std::uint32_t(swap.layer), std::uint32_t(layer.free_slots.size()));
        }
        layer.expert_of[std::size_t(slot)] = swap.in;
        layer.slot_of[expert] = slot;
        layer.pending[expert] = 1;
        tier_->set(swap.layer, swap.in, ExpertTier::State::Pending);
        for (int k = 0; k < 3; ++k) {
            const ExpertBank& bank = layer.bank(k);
            CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(slot) + layer.offset(k),
                                       bank.host[expert], std::size_t(bank.expert_bytes),
                                       cudaMemcpyHostToDevice, layer.banks.stream));
            stats_.copied_bytes += std::uint64_t(bank.expert_bytes);
        }
        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        layer.pending[expert] = 0;
        layer.point_slot(swap.in, slot);
        tier_->set(swap.layer, swap.in, ExpertTier::State::Held);
        upload(layer, layer.banks.stream);
        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        ++stats_.admitted;
    }
}

std::vector<std::vector<std::uint64_t>> ExpertCache::totals() const {
    std::lock_guard lock(mutex_);
    std::vector<std::vector<std::uint64_t>> out;
    out.reserve(layers_.size());
    for (const Layer& layer : layers_) { out.push_back(layer.total); }
    return out;
}

std::vector<std::vector<std::uint32_t>> ExpertCache::cached_experts() const {
    std::lock_guard lock(mutex_);
    std::vector<std::vector<std::uint32_t>> out;
    out.reserve(layers_.size());
    for (const Layer& layer : layers_) {
        std::vector<std::uint32_t> list;
        for (const std::int32_t expert : layer.expert_of) {
            if (expert >= 0) { list.push_back(static_cast<std::uint32_t>(expert)); }
        }
        out.push_back(std::move(list));
    }
    return out;
}

std::vector<std::vector<std::uint64_t>> ExpertCache::take_recent_totals() {
    std::lock_guard lock(mutex_);
    std::vector<std::vector<std::uint64_t>> out;
    out.reserve(layers_.size());
    for (Layer& layer : layers_) {
        out.push_back(std::move(layer.recent));
        layer.recent.assign(layer.experts(), 0);
    }
    return out;
}

const void* ExpertCache::cached(std::size_t index, int k, std::int32_t expert) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto e       = static_cast<std::size_t>(expert);
    return layer.slot_of.at(e) >= 0 && !layer.pending[e] ? layer.current[k][e] : nullptr;
}

ExpertCacheStats ExpertCache::stats() const noexcept {
    std::lock_guard lock(mutex_);
    return stats_;
}

void ExpertCache::hand_over(std::size_t index) {
    std::lock_guard lock(mutex_);
    layers_.at(index).handed_over = true;
}

bool ExpertCache::admit(std::size_t index, std::int32_t expert, int pairs,
                        std::span<const unsigned char> in_use, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || layer.slots == 0 || expert < 0 ||
        std::size_t(expert) >= layer.experts() || layer.slot_of[std::size_t(expert)] >= 0 ||
        in_use.size() < layer.experts()) {
        return false;
    }
    // Slim's safe admission: the incoming expert must already own its pinned host cell (it is
    // copied from there by the misses), and a victim may only be replaced when it already has a
    // host cell to fall back to -- no synchronous write-back in the miss service. Its cell stays
    // its home; the incoming keeps its own cell too, so a later reclaim or swap has both sides
    // host-backed.
    if (slim_ && (layer.host_cell[std::size_t(expert)] < 0 ||
                  layer.bank(0).host[std::size_t(expert)] == nullptr)) {
        return false;
    }
    std::int32_t slot = -1;
    out               = Admitted{};
    if (!layer.free_slots.empty()) {
        slot = layer.free_slots.back();
        layer.free_slots.pop_back();
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    } else {
        const auto victim = tier_->admission_victim(index, expert, float(std::max(pairs, 1)), in_use);
        if (victim.expert < 0) {
            return false;
        }
        slot = layer.slot_of[std::size_t(victim.expert)];
        if (slot < 0 || layer.pending[std::size_t(victim.expert)]) { return false; }
        if (slim_ && (layer.host_cell[std::size_t(victim.expert)] < 0 ||
                      layer.bank(0).host[std::size_t(victim.expert)] == nullptr)) {
            return false;
        }
        out.victim                                = victim.expert;
        layer.slot_of[std::size_t(victim.expert)] = -1;
        for (int k = 0; k < 3; ++k) { out.victim_entry[k] = layer.device_bank(k)[std::size_t(victim.expert)]; }
        layer.point_device(victim.expert);
        tier_->set(index, victim.expert, ExpertTier::State::Out);
    }
    place(layer, index, expert, slot, out);
    return true;
}

bool ExpertCache::admit_free(std::size_t index, std::int32_t expert, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || layer.free_slots.empty() || expert < 0 ||
        std::size_t(expert) >= layer.experts() || layer.slot_of[std::size_t(expert)] >= 0) {
        return false;
    }
    if (slim_ && (layer.host_cell[std::size_t(expert)] < 0 ||
                  layer.bank(0).host[std::size_t(expert)] == nullptr)) {
        return false;
    }
    out                      = Admitted{};
    const std::int32_t slot = layer.free_slots.back();
    layer.free_slots.pop_back();
    tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    place(layer, index, expert, slot, out);
    return true;
}

void ExpertCache::place(Layer& layer, std::size_t index, std::int32_t expert, std::int32_t slot,
                        Admitted& out) {
    // The caller copies the expert and counts its bytes.
    for (int k = 0; k < 3; ++k) { out.slot[k] = layer.slot_base(slot) + layer.offset(k); }
    layer.point_slot(expert, slot);
    // The caller patches the device tables itself; the mirror only keeps them for later uploads.
    layer.dirty                        = false;
    layer.slot_of[std::size_t(expert)] = slot;
    layer.expert_of[std::size_t(slot)] = expert;
    layer.fresh[std::size_t(expert)]   = 1;
    layer.miss_streak[std::size_t(expert)] = 0;
    tier_->set(index, expert, ExpertTier::State::Held);
    ++stats_.admitted;
}

std::array<void*, 3> ExpertCache::tables(std::size_t index) const {
    const Layer& layer = layers_.at(index);
    return {layer.banks.gate.table, layer.banks.up.table, layer.banks.down.table};
}

ExpertCache::Ranges ExpertCache::storage(std::size_t index) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto range   = [](const DeviceBuffer& buffer) {
        const auto begin = reinterpret_cast<std::uintptr_t>(buffer.p);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + buffer.bytes};
    };
    const auto block = [&](const Layer::Block& lent) {
        const auto begin = reinterpret_cast<std::uintptr_t>(lent.base);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + std::uint64_t(lent.count) * layer.slot_bytes};
    };
    return {range(layer.storage), range(layer.extra),   block(layer.lent[0]),
            block(layer.lent[1]), block(layer.lent[2]), block(layer.lent[3])};
}

std::vector<std::uint64_t> ExpertCache::grow(std::span<const std::uint64_t> bytes_by_rank) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty()) { throw std::logic_error("expert cache: grow before lending buffers"); }
    std::vector<std::uint64_t> added(bytes_by_rank.size(), 0);
    // As at construction: the profile's ranking from where construction stopped, the MTP block
    // its even share, else the same number of slots for every growing layer of a rank.
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        if (layer.extra.p == nullptr && layer.slots < layer.experts()) {
            on_rank[layer.banks.rank].push_back(index);
        }
    }
    for (const auto& [rank, members] : on_rank) {
        if (rank >= bytes_by_rank.size()) { continue; }
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<std::uint32_t> have;
        std::vector<const std::vector<std::uint64_t>*> ranked;
        std::size_t mtp = members.size();
        for (std::size_t i = 0; i < members.size(); ++i) {
            const std::size_t index = members[i];
            slot_bytes.push_back(layers_[index].slot_bytes);
            experts.push_back(layers_[index].experts());
            have.push_back(layers_[index].slots);
            ranked.push_back(profile_.empty() ? nullptr : &profile_[index]);
            if (index == mtp_) { mtp = i; }
        }
        const auto more = share_slots(bytes_by_rank[rank], slot_bytes, experts, have, ranked, mtp);
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (more[i] == 0) { continue; }
            const std::size_t index = members[i];
            Layer& layer            = layers_[index];
            RankBinding bind(device_, rank);
            layer.extra = DeviceBuffer(std::size_t(more[i]) * layer.slot_bytes);
            layer.extra.fill(0);
            layer.base_slots  = layer.slots;
            layer.extra_slots = more[i];
            for (std::uint32_t s = 0; s < more[i]; ++s) {
                layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(layer.slots + s));
            }
            layer.slots += more[i];
            layer.expert_of.resize(layer.slots, -1);
            stats_.slots += more[i];
            added[rank] += std::uint64_t(more[i]) * layer.slot_bytes;
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
    }
    return added;
}

std::vector<std::uint64_t> ExpertCache::lend(std::span<const Loan> loans) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty()) { throw std::logic_error("expert cache: buffers are lent once"); }
    std::vector<std::uint64_t> added(device_.size(), 0);
    // Slim lends the wide calls' workspace buffers too: every lent-slot expert keeps its pinned
    // host cell, so reclaim only switches the table back to the cell and give_back refills the
    // slots with no write-back copy.
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    std::map<std::size_t, std::size_t> lent_by_rank;
    for (const Loan& loan : loans) {
        if (loan.rank >= device_.size() || loan.base == nullptr || loan.bytes == 0) {
            throw std::invalid_argument("expert cache: a lent buffer needs a rank and bytes");
        }
        const std::size_t k = lent_by_rank[loan.rank]++;
        if (k >= std::tuple_size_v<decltype(Layer::lent)>) {
            throw std::invalid_argument("expert cache: at most four lent buffers a rank");
        }
        const auto it = on_rank.find(loan.rank);
        if (it == on_rank.end()) { continue; }
        // As grow shares: the same number of slots for every layer that is not full.
        std::vector<std::size_t> members;
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<std::uint32_t> have;
        for (const auto index : it->second) {
            const Layer& layer = layers_[index];
            if (layer.slots >= layer.experts()) { continue; }
            members.push_back(index);
            slot_bytes.push_back(layer.slot_bytes);
            experts.push_back(layer.experts());
            have.push_back(layer.slots);
        }
        const auto more = share_slots(loan.bytes, slot_bytes, experts, have,
                                      std::vector<const std::vector<std::uint64_t>*>(members.size(), nullptr),
                                      members.size());
        RankBinding bind(device_, loan.rank);
        CUDA_CHECK(ninfer::fill_and_wait(loan.base, 0, loan.bytes));
        auto* at = static_cast<std::byte*>(loan.base);
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (more[i] == 0) { continue; }
            const std::size_t index = members[i];
            Layer& layer            = layers_[index];
            if (layer.lent_end() == layer.lent_first) { layer.lent_first = layer.slots; }
            layer.lent[k] = {at, more[i]};
            at += std::size_t(more[i]) * layer.slot_bytes;
            // Taken after the cache's own free slots, which survive the next prompt.
            for (std::uint32_t s = 0; s < more[i]; ++s) {
                layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(layer.slots + s));
            }
            layer.slots += more[i];
            layer.expert_of.resize(layer.slots, -1);
            stats_.slots += more[i];
            added[loan.rank] += std::uint64_t(more[i]) * layer.slot_bytes;
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
    }
    loans_.assign(loans.begin(), loans.end());
    for (const auto& [rank, count] : lent_by_rank) { holding_[rank] = 1; }
    return added;
}

void ExpertCache::reclaim(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || !holding_[rank]) { return; }
    const auto debug_start = std::chrono::steady_clock::now();
    std::uint64_t debug_copies = 0;
    RankBinding bind(device_, rank);
    // A round's copies may be writing lent slots: they land first.
    CUDA_CHECK(ninfer::wait_for_stream(side_[rank]));
    land();
    cudaStream_t compute = nullptr;
    if (slim_) {
        // Slim host placement: experts in lent slots all have a pinned host cell, so they simply
        // go back to it (no own-slot relocation, and no victim is evicted here). The durable
        // slots were never touched by the lent experts.
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            Layer& layer = layers_[index];
            if (layer.banks.rank != rank || layer.lent_end() == layer.lent_first) { continue; }
            compute = layer.banks.stream;
            for (std::uint32_t slot = layer.lent_first; slot < layer.lent_end(); ++slot) {
                const std::int32_t expert = layer.expert_of[slot];
                if (expert >= 0 && layer.slot_of[std::size_t(expert)] == std::int32_t(slot)) {
                    if (layer.host_cell[std::size_t(expert)] < 0) {
                        // A swap moved this expert into a lent slot and its former cell went to
                        // the free list: give it a cell back and write the slot's bytes there.
                        if (layer.slim_free_cells.empty()) {
                            throw std::logic_error("slim reclaim: no free host cell for a lent expert");
                        }
                        const std::int32_t cell = layer.slim_free_cells.back();
                        layer.slim_free_cells.pop_back();
                        layer.host_cell[std::size_t(expert)] = cell;
                        std::byte* const host =
                            layer.host_pages->data() + std::size_t(cell) * layer.host_stride;
                        const std::byte* const alias = layer.host_pages->device_alias(
                            std::size_t(cell) * layer.host_stride, layer.host_stride);
                        ExpertBank* const banks[3] = {&layer.banks.gate, &layer.banks.up,
                                                      &layer.banks.down};
                        for (int k = 0; k < 3; ++k) {
                            banks[k]->host[std::size_t(expert)] =
                                host + layer.offset(k);
                            banks[k]->device[std::size_t(expert)] =
                                alias + layer.offset(k);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(host, layer.slot_base(std::int32_t(slot)),
                                                   std::size_t(layer.slot_bytes),
                                                   cudaMemcpyDeviceToHost, layer.banks.stream));
                        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
                    }
                    layer.slot_of[std::size_t(expert)] = -1;
                    layer.point_device(expert);
                    tier_->set(index, expert, ExpertTier::State::Out);
                }
                layer.expert_of[slot] = -1;
            }
            std::vector<std::int32_t> own;
            for (const std::int32_t slot : layer.free_slots) {
                if (std::uint32_t(slot) < layer.lent_first) { own.push_back(slot); }
            }
            layer.free_slots = std::move(own);
            if (layer.dirty) { upload(layer, layer.banks.stream); }
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
        if (compute != nullptr) {
            CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
            CUDA_CHECK(cudaStreamWaitEvent(transfer, handover_[rank], 0));
        }
        if (std::getenv("NINFER_SLIM_DEBUG") != nullptr) {
            std::fprintf(stderr, "SLIM_RECLAIM rank=%zu copies=%llu ms=%.2f\n", rank,
                         static_cast<unsigned long long>(debug_copies),
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - debug_start)
                             .count());
        }
        holding_[rank] = 0;
        return;
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || layer.lent_end() == layer.lent_first) { continue; }
        compute = layer.banks.stream;
        const auto count = [&](std::int32_t expert) { return tier_->count(index, expert); };
        std::vector<std::int32_t> leaving;
        for (auto slot = layer.lent_first; slot < layer.lent_end(); ++slot) {
            if (layer.expert_of[slot] >= 0) { leaving.push_back(layer.expert_of[slot]); }
            layer.expert_of[slot] = -1;
        }
        std::stable_sort(leaving.begin(), leaving.end(),
                         [&](std::int32_t a, std::int32_t b) { return count(a) > count(b); });
        // The cache's own slots a leaving expert may take: the free ones, then the coldest held.
        std::vector<std::int32_t> own_free, colder;
        for (const auto slot : layer.free_slots) {
            if (std::uint32_t(slot) < layer.lent_first) { own_free.push_back(slot); }
        }
        for (std::uint32_t slot = 0; slot < layer.lent_first; ++slot) {
            const auto expert = layer.expert_of[slot];
            if (expert >= 0 && !layer.pending[std::size_t(expert)]) { colder.push_back(std::int32_t(slot)); }
        }
        std::stable_sort(colder.begin(), colder.end(), [&](std::int32_t a, std::int32_t b) {
            return count(layer.expert_of[std::size_t(a)]) < count(layer.expert_of[std::size_t(b)]);
        });
        std::size_t next = 0;
        for (const auto expert : leaving) {
            const auto from = layer.slot_of[std::size_t(expert)];
            std::int32_t to = -1;
            if (!own_free.empty()) {
                to = own_free.back();
                own_free.pop_back();
            } else if (next < colder.size() &&
                       count(layer.expert_of[std::size_t(colder[next])]) < count(expert)) {
                to                 = colder[next++];
                const auto victim  = layer.expert_of[std::size_t(to)];
                layer.slot_of[std::size_t(victim)] = -1;
                layer.point_device(victim);
                tier_->set(index, victim, ExpertTier::State::Out);
            }
            if (to < 0) {
                layer.slot_of[std::size_t(expert)] = -1;
                layer.point_device(expert);
                tier_->set(index, expert, ExpertTier::State::Out);
                continue;
            }
            CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(to), layer.slot_base(from), layer.slot_bytes,
                                       cudaMemcpyDeviceToDevice, layer.banks.stream));
            layer.slot_of[std::size_t(expert)] = to;
            layer.expert_of[std::size_t(to)]   = expert;
            layer.point_slot(expert, to);
        }
        layer.free_slots = std::move(own_free);
        if (layer.dirty) { upload(layer, layer.banks.stream); }
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(transfer, handover_[rank], 0));
    }
    holding_[rank] = 0;
}

void ExpertCache::give_back(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || holding_[rank] || loans_.empty()) { return; }
    const auto debug_start = std::chrono::steady_clock::now();
    std::uint64_t debug_copies = 0, debug_bytes = 0;
    RankBinding bind(device_, rank);
    cudaStream_t compute = nullptr;
    for (const Layer& layer : layers_) {
        if (layer.banks.rank == rank) { compute = layer.banks.stream; }
    }
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], transfer));
        CUDA_CHECK(cudaStreamWaitEvent(compute, handover_[rank], 0));
        // A slot's down matrix is followed by zeros, which the wide calls' copies overwrote.
        for (const Loan& loan : loans_) {
            if (loan.rank == rank) { CUDA_CHECK(cudaMemsetAsync(loan.base, 0, loan.bytes, compute)); }
        }
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(side_[rank], handover_[rank], 0));
    }
    // The returned slots take the most routed experts outside the cache at once, rather than over
    // the rounds of the decode that follows: their copies run on the side stream after the
    // zeroing, and a layer's experts serve once its copies have landed. The rest stay free.
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || layer.lent_end() == layer.lent_first) { continue; }
        const auto count = [&](std::int32_t expert) { return tier_->count(index, expert); };
        std::vector<std::int32_t> missing;
        for (std::int32_t expert = 0; expert < std::int32_t(layer.experts()); ++expert) {
            if (layer.slot_of[std::size_t(expert)] < 0 &&
                layer.bank(0).host[std::size_t(expert)] != nullptr &&
                count(expert) >= tier_->options().min_count) {
                missing.push_back(expert);
            }
        }
        const std::size_t take =
            std::min<std::size_t>(layer.lent_end() - layer.lent_first, missing.size());
        std::partial_sort(missing.begin(), missing.begin() + std::ptrdiff_t(take), missing.end(),
                          [&](std::int32_t a, std::int32_t b) { return count(a) > count(b); });
        const cudaEvent_t done = take != 0 ? take_event(rank) : nullptr;
        auto slot = layer.lent_first;
        for (std::size_t i = 0; i < take; ++i, ++slot) {
            const std::int32_t expert           = missing[i];
            layer.expert_of[slot]               = expert;
            layer.slot_of[std::size_t(expert)]  = std::int32_t(slot);
            layer.pending[std::size_t(expert)]  = 1;
            tier_->set(index, expert, ExpertTier::State::Pending);
            for (int k = 0; k < 3; ++k) {
                const ExpertBank& bank = layer.bank(k);
                CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(std::int32_t(slot)) + layer.offset(k),
                                           bank.host[std::size_t(expert)],
                                           std::size_t(bank.expert_bytes), cudaMemcpyHostToDevice,
                                           side_[rank]));
                stats_.copied_bytes += std::uint64_t(bank.expert_bytes);
            }
            ++stats_.admitted;
            ++debug_copies;
            debug_bytes += std::uint64_t(layer.slot_bytes);
            copies_.push_back({index, expert, std::int32_t(slot), done});
        }
        if (done != nullptr) { CUDA_CHECK(cudaEventRecord(done, side_[rank])); }
        for (; slot < layer.lent_end(); ++slot) {
            layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(slot));
        }
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
    holding_[rank] = 1;
    if (std::getenv("NINFER_SLIM_DEBUG") != nullptr) {
        std::fprintf(stderr, "SLIM_GIVE_BACK rank=%zu copies=%llu bytes=%.1f MiB ms=%.2f\n", rank,
                     static_cast<unsigned long long>(debug_copies),
                     double(debug_bytes) / (1024.0 * 1024.0),
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - debug_start)
                         .count());
    }
}

} // namespace ninfer::models::qwen4_exp
