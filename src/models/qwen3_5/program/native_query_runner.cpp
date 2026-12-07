#include "models/qwen3_5/program/native_query_runner.h"
#include "models/qwen3_5/program/native_layerwise_staging.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/vision.h"
#include "core/layout.h"
#include "kvmem/query_projection_tape.hpp"
#include "ninfer/ops/scalar.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {
namespace {
enum Plane : std::uint32_t { Query, Key, Value, Gate, Residual, CachePosition, RopePosition, KeySum,
                            RopePosition1, RopePosition2 };
std::uint32_t rope_plane(std::uint32_t axis) {
    if (axis>2) throw std::logic_error("invalid native Query RoPE axis");
    return axis?RopePosition1+axis-1:RopePosition;
}
void validate_axes(std::uint32_t axes) {
    if (axes!=1 && axes!=3) throw std::invalid_argument("native Query requires one or three native RoPE axes");
}
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) throw std::length_error("native Query activation extent overflow");
    return a + b;
}
std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::length_error("native Query activation extent overflow");
    return a * b;
}
std::size_t addressable(std::uint64_t bytes) {
    if (bytes > SIZE_MAX) throw std::length_error("native Query activation exceeds host addressing");
    return static_cast<std::size_t>(bytes);
}
std::int32_t dim(std::uint64_t n) {
    if (!n || n > INT32_MAX) throw std::invalid_argument("native Query tensor dimension exceeds int32");
    return static_cast<std::int32_t>(n);
}
std::uint64_t row_bytes(const kvmem::QueryProjectionLayout& layout) {
    std::uint64_t bytes = 0;
    for (const auto& plane : layout.planes) bytes = add(bytes, plane.row_stride);
    return bytes;
}
} // namespace

std::uint64_t native_query_device_bound(const TextConfig& config,std::uint32_t chunk) {
    return native_query_device_bound(config,chunk,1);
}
std::uint64_t native_query_staging_bytes(const TextConfig& config,std::uint32_t chunk) {
    return native_query_staging_bytes(config,chunk,1);
}
std::uint64_t native_query_tensor_staging_bytes(const TextConfig& config,std::uint32_t chunk,std::uint32_t ranks) {
    return native_query_tensor_staging_bytes(config,chunk,ranks,1);
}
std::uint64_t native_query_mtp_device_bound(const TextConfig& config,std::uint32_t chunk) {
    return native_query_mtp_device_bound(config,chunk,1);
}

std::uint64_t native_query_device_bound(const TextConfig& config,std::uint32_t chunk,std::uint32_t axes) {
    validate_axes(axes);
    if (!config.attention || !chunk) throw std::invalid_argument("native Query storage requires attention geometry");
    const auto row=add(add(multiply(4,config.attention->query_width()),multiply(4,config.attention->key_width())),
        add(multiply(4,config.hidden_size),8+4*axes));
    // Stable native planes plus rank-local table/origin controls. Each rank
    // has its own allocation; no rank follows a pointer into another device.
    return add(add(multiply(row,chunk),multiply(4,config.vocab_size)),13*256);
}
std::uint64_t native_query_staging_bytes(const TextConfig& config,std::uint32_t chunk,std::uint32_t axes) {
    validate_axes(axes);
    if (!config.attention || !chunk) throw std::invalid_argument("native Query staging requires attention geometry");
    return multiply(chunk,add(add(multiply(4,config.attention->query_width()),multiply(8,config.attention->key_width())),
        add(multiply(2,config.hidden_size),4+4*axes)));
}
std::uint64_t native_query_tensor_staging_bytes(const TextConfig& config,std::uint32_t chunk,std::uint32_t ranks,std::uint32_t axes) {
    validate_axes(axes);
    if (!config.attention || !chunk || !ranks) throw std::invalid_argument("native tensor Query staging requires attention geometry");
    // One local native projection frame plus an exact full-head Query/sum
    // tile. No floating conversion or rank-average score is stored here.
    return add(add(native_query_staging_bytes(config,chunk,axes),multiply(multiply(chunk,ranks-1),
        add(multiply(2,config.hidden_size),4+4*axes))),multiply(chunk,
        std::max(multiply(2,config.attention->query_width()),multiply(4,config.attention->key_width()))));
}
std::uint64_t native_query_mtp_device_bound(const TextConfig& config,std::uint32_t chunk,std::uint32_t axes) {
    validate_axes(axes);
    const auto base=native_query_device_bound(config,chunk,axes);
    LayoutBuilder controls;
    controls.add_tensor(DType::I32,{dim(chunk)},256,"MTP stable IDs");
    controls.add_tensor(DType::I32,{dim(chunk)},256,"MTP stable cache positions");
    controls.add_tensor(DType::I32,{dim(chunk),dim(axes)},256,"MTP stable RoPE positions");
    if (axes==3) controls.add_tensor(DType::BF16,{dim(config.hidden_size),dim(chunk)},256,"MTP shifted composed input");
    return add(add(base,255)/256*256,controls.finish(256));
}

struct NativeLayerwiseQueryExecution::Impl {
    execution::Parameters const* parameters;
    const TextConfig& config;
    DeviceContext& device;
    WorkspaceArena& execution_workspace;
    kvmem::LayerwiseQueryRequest& request;
    const kvmem::LayerwiseQueryIdentity identity;
    NativeQueryRunnerBindings bindings;
    NativeQueryPromptInput prompt_input;
    std::uint32_t rope_axes=1;
    std::uint32_t mean_block=64;
    struct InputTile {std::uint64_t begin;std::uint32_t count;};
    std::vector<InputTile> tiles;
    NativeQueryRunnerStage stage = NativeQueryRunnerStage::Embedding;
    std::uint32_t chunk, layer = 0, attention = 0;
    std::int32_t rope_delta, source_slot, destination_slot;
    std::uint64_t cursor, tape_peak = 0, pin_bytes = 0, gpu_bytes = 0;
    bool use_disk = false, took_landing_events = false;
    execution::StageRuntime* stages;
    bool tensor = false;
    std::size_t attention_ranks=0, exchange_slot=0;
    std::uint64_t tensor_staging_offset=0;
    bool tensor_table_valid=false;
    std::int32_t tensor_table_row=-1;
    std::array<std::int32_t, 4> ranges{};
    kvmem::QueryProjectionLayout residual_layout, projected_layout;
    std::unique_ptr<kvmem::HostKvStorage> activation_ram;
    std::unique_ptr<kvmem::HostKvStorage> activation_metadata;
    std::unique_ptr<kvmem::HostKvReservation> metadata_controls;
    std::uint64_t max_chunks=0;
    std::unique_ptr<kvmem::SpillFile> activation_disk;
    std::unique_ptr<DeviceArena> stable;
    std::unique_ptr<PinnedHostBuffer> staging;
    struct RankStorage {
        execution::PreparedLayerQueryStorage capacity;
        Tensor ids, hidden, logits, table_row, origin;
    };
    std::vector<RankStorage> ranks;
    Tensor tail;
    std::shared_ptr<kvmem::QueryProjectionTape> input,output,original_input;
    std::unique_ptr<kvmem::QueryProjectionTape> projection;
    std::vector<std::unique_ptr<execution::PreparedLayerQuery>> prepared;
    struct TensorProjection {
        std::uint32_t query_begin=0,query_heads=0,key_begin=0,key_heads=0;
        std::uint64_t staging_offset=0;
        kvmem::QueryProjectionLayout layout;
        std::unique_ptr<kvmem::QueryProjectionTape> tape;
        std::vector<std::unique_ptr<execution::PreparedLayerQuery>> prepared;
    };
    std::vector<TensorProjection> tensor_projection;

    Impl(execution::PrefillContext& context, kvmem::LayerwiseQueryRequest& transaction,
         NativeQueryActivationLimits limits, NativeQueryRunnerBindings hooks, std::int32_t delta,NativeQueryPromptInput source)
        : parameters(&context.execution.parameters), config(parameters->model.config().text),
          device(context.execution.device),execution_workspace(context.execution.work), request(transaction), identity(request.identity()),
          bindings(std::move(hooks)), prompt_input(source),rope_axes(source.prompt?3:1),
          chunk(limits.max_tile_tokens ? std::min(context.execution.prefill_chunk,limits.max_tile_tokens)
                                       : native_query_tile_capacity(context.execution.prefill_chunk)),
          rope_delta(delta),
          source_slot(context.state_source_slot), destination_slot(context.state_destination_slot),
          cursor(identity.evaluation.begin),stages(context.execution.stages),
          tensor(stages && stages->tensor_parallel.has_value()) {
        if (!kvmem::valid_layerwise_query_identity(identity) || identity.evaluation.begin % 64 ||
            identity.evaluation.end > INT32_MAX || !chunk || !config.attention ||
            !config.full_attention_layers || !bindings.score || !bindings.restore ||
            bindings.historical_tokens > UINT32_MAX - (identity.evaluation.end - identity.evaluation.begin) ||
            std::int64_t(identity.evaluation.begin) + rope_delta < 0 ||
            std::int64_t(identity.evaluation.end - 1) + rope_delta > INT32_MAX)
            throw std::invalid_argument("native Query requires an admitted aligned source and bounded native geometry");
        if ((!source.prompt && source.vision) || (source.prompt &&
            (source.prompt->positions.size()!=3*source.prompt->token_ids.size() ||
             source.prompt->token_types.size()!=source.prompt->token_ids.size() ||
             identity.evaluation.end!=source.prompt->token_ids.size())))
            throw std::invalid_argument("native Query composed input lost its complete trusted prompt/positions");
        if (source.prompt && !source.vision && std::any_of(
            source.prompt->token_types.begin()+static_cast<std::ptrdiff_t>(identity.evaluation.begin),
            source.prompt->token_types.end(),[](auto type){return type!=0;}))
            throw std::invalid_argument("native Query visual rows require their real Vision input session");
        if (source.prompt) for (auto value:source.prompt->positions)
            if (value<0) throw std::invalid_argument("native Query original RoPE position is negative");
        validate_context(context);
        DeviceBinding device_binding(device.device);
        if (context.execution.memory_statistics)
            mean_block = context.execution.memory_statistics->ranks.at(0).block_tokens;
        if (mean_block != 32 && mean_block != 64)
            throw std::invalid_argument("native Query has unsupported Mean-K capture geometry");
        if (bindings.commit_mean && context.execution.memory_statistics == nullptr)
            throw std::invalid_argument("native Query Mean-K publication requires native statistics buffers");
        const auto rows = identity.evaluation.end - identity.evaluation.begin;
        chunk = std::min(chunk, static_cast<std::uint32_t>(rows));
        const std::uint64_t h = config.hidden_size, q = config.attention->query_width(),
                            k = config.attention->key_width();
        residual_layout = {"ninfer.layerwise.bf16-residual", 1, {{Residual, multiply(h, 2)}}};
        projected_layout = {"ninfer.layerwise.pre-rope-bf16-qkv-gate-residual-i32-fp32-sums", 1,
            {{Query, multiply(q, 2)}, {Key, multiply(k, 2)}, {Value, multiply(k, 2)},
             {Gate, multiply(q, 2)}, {Residual, multiply(h, 2)}, {CachePosition, 4},
             {RopePosition, 4}, {KeySum, multiply(k, 4)}}};
        if (rope_axes==3) {
            projected_layout.planes.insert(projected_layout.planes.end()-1,
                {{RopePosition1,4},{RopePosition2,4}});
            projected_layout.format += ".mrope-3axis";
        }
        // Count without allocating: native item boundaries can produce more
        // tiles than ceil(P/chunk). Reserve their entire directory first.
        for (auto begin=identity.evaluation.begin;begin<identity.evaluation.end;) {
            const auto nominal=static_cast<std::uint32_t>(std::min<std::uint64_t>(chunk,identity.evaluation.end-begin));
            const auto count=source.vision?source.vision->planned_chunk_length(static_cast<std::uint32_t>(begin),nominal):nominal;
            if (!count || count>nominal) throw std::logic_error("native Query input tile made invalid progress");
            ++max_chunks;begin+=count;
        }
        auto projection_rows=row_bytes(projected_layout);
        auto projection_metadata=kvmem::QueryProjectionTape::metadata_bound(projected_layout,max_chunks);
        std::uint64_t tensor_controls=0;
        if (tensor) {
            const auto& tp=*stages->tensor_parallel;
            const auto group=config.attention->num_attention_heads/config.attention->num_key_value_heads;
            tensor_projection.resize(device.size());projection_rows=0;projection_metadata=0;
            std::uint32_t query_next=0,key_next=0;
            for (std::size_t rank=0;rank<device.size();++rank) {
                const auto& share=tp.shares.at(rank);const auto& local=tp.shards.at(rank);
                auto& target=tensor_projection[rank];
                if (share.attention_positions || share.kv_head_end<share.kv_head_begin)
                    throw std::invalid_argument("native Query requires a fixed heads tensor partition");
                // Native Heads sharding binds every KV head with its GQA
                // query group. query_head_* describe the Positions merge,
                // not the projected Q range of a Heads weight shard.
                target.query_begin=share.kv_head_begin*group;
                target.query_heads=(share.kv_head_end-share.kv_head_begin)*group;
                target.key_begin=share.kv_head_begin;target.key_heads=share.kv_head_end-share.kv_head_begin;
                if (!target.key_heads) {
                    if (target.query_heads) throw std::logic_error("native tensor Query has heads without their KV share");
                    target.layout={"ninfer.layerwise.tensor-rank"+std::to_string(rank)+".residual-only",1,{{Residual,multiply(h,2)}}};
                    tensor_controls=add(tensor_controls,add(target.layout.format.capacity(),
                        multiply(target.layout.planes.capacity(),sizeof(kvmem::QueryProjectionPlane))));
                    continue;
                }
                if (rank!=attention_ranks || target.query_begin!=query_next || target.key_begin!=key_next ||
                    !local.attention || local.attention->head_dim!=config.attention->head_dim ||
                    local.attention->num_attention_heads!=target.query_heads ||
                    local.attention->num_key_value_heads!=target.key_heads)
                    throw std::logic_error("native tensor Query head ranges are not the complete original partition");
                query_next+=target.query_heads;key_next+=target.key_heads;++attention_ranks;
                const auto lq=local.attention->query_width(),lk=local.attention->key_width();
                target.layout={"ninfer.layerwise.tensor-rank"+std::to_string(rank)+".q"+
                    std::to_string(target.query_begin)+".k"+std::to_string(target.key_begin)+".pre-rope-native",1,
                    {{Query,multiply(lq,2)},{Key,multiply(lk,2)},{Value,multiply(lk,2)},
                     {Gate,multiply(lq,2)},{Residual,multiply(h,2)},{CachePosition,4},{RopePosition,4},{KeySum,multiply(lk,4)}}};
                if (rope_axes==3) target.layout.planes.insert(target.layout.planes.end()-1,
                    {{RopePosition1,4},{RopePosition2,4}});
                projection_rows=add(projection_rows,row_bytes(target.layout));
                projection_metadata=add(projection_metadata,kvmem::QueryProjectionTape::metadata_bound(target.layout,max_chunks));
                tensor_controls=add(tensor_controls,add(target.layout.format.capacity(),
                    multiply(target.layout.planes.capacity(),sizeof(kvmem::QueryProjectionPlane))));
                tensor_controls=add(tensor_controls,multiply(max_chunks,
                    sizeof(std::unique_ptr<execution::PreparedLayerQuery>)+sizeof(execution::PreparedLayerQuery)));
            }
            if (!attention_ranks || query_next!=config.attention->num_attention_heads || key_next!=config.attention->num_key_value_heads)
                throw std::logic_error("native tensor Query does not cover every original attention head");
            tensor_controls=add(tensor_controls,multiply(device.size(),sizeof(TensorProjection)));
        }
        const auto residual_tapes=source.prompt && source.retain_for_mtp?3u:2u;
        tape_peak = multiply(rows, add(multiply(row_bytes(residual_layout), residual_tapes), projection_rows));
        const auto control_bytes=add(add(multiply(max_chunks,sizeof(InputTile)),multiply(chunk,4)),add(tensor_controls,add(add(sizeof(Impl),multiply(device.size(),sizeof(RankStorage))),add(
            multiply(max_chunks,sizeof(std::unique_ptr<execution::PreparedLayerQuery>)+sizeof(execution::PreparedLayerQuery)),
            add(residual_layout.format.capacity()+projected_layout.format.capacity(),
                multiply(residual_layout.planes.capacity()+projected_layout.planes.capacity(),sizeof(kvmem::QueryProjectionPlane)))))));
        const auto metadata_peak=add(control_bytes,add(
            multiply(residual_tapes,kvmem::QueryProjectionTape::metadata_bound(residual_layout,max_chunks)),
            projection_metadata));
        if (!limits.metadata_host_bytes || limits.metadata_host_bytes==UINT64_MAX || metadata_peak>limits.metadata_host_bytes)
            throw std::length_error("native Query complete activation metadata exceeds explicit resources");
        activation_metadata=std::make_unique<kvmem::HostKvStorage>(limits.metadata_host_bytes);
        metadata_controls=std::make_unique<kvmem::HostKvReservation>(activation_metadata->reserve(control_bytes));
        tiles.reserve(addressable(max_chunks));
        for (auto begin=identity.evaluation.begin;begin<identity.evaluation.end;) {
            const auto nominal=static_cast<std::uint32_t>(std::min<std::uint64_t>(chunk,identity.evaluation.end-begin));
            const auto count=source.vision?source.vision->planned_chunk_length(static_cast<std::uint32_t>(begin),nominal):nominal;
            tiles.push_back({begin,count});begin+=count;
        }
        if (tiles.capacity()>max_chunks || tiles.size()!=max_chunks)
            throw std::length_error("native Query input tile directory exceeded admission");
        pin_bytes = multiply(chunk, row_bytes(projected_layout));
        tensor_staging_offset=pin_bytes;
        if (tensor) {
            tensor_staging_offset=0;
            for (auto& rank:tensor_projection) {
                rank.staging_offset=tensor_staging_offset;
                tensor_staging_offset=add(tensor_staging_offset,multiply(chunk,row_bytes(rank.layout)));
            }
            pin_bytes=native_query_tensor_staging_bytes(config,chunk,static_cast<std::uint32_t>(device.size()),rope_axes);
            if (tensor_staging_offset>pin_bytes || multiply(chunk,
                std::max(multiply(2,q),multiply(4,k)))>pin_bytes-tensor_staging_offset)
                throw std::logic_error("native tensor Query staging bound missed its rank-owned regions");
        }
        if (limits.host_bytes < pin_bytes || pin_bytes>limits.staging_host_bytes)
            throw std::length_error("native Query activation RAM cannot admit its bounded transfer staging");
        const auto ram_tapes = limits.host_bytes - pin_bytes;
        if (tape_peak <= ram_tapes) activation_ram = std::make_unique<kvmem::HostKvStorage>(ram_tapes);
        else {
            if (tape_peak > limits.disk_bytes || limits.disk_directory.empty())
                throw std::length_error("native Query complete activation peak exceeds explicit RAM/SSD resources");
            use_disk = true;
            activation_disk = std::make_unique<kvmem::SpillFile>(limits.disk_directory, limits.disk_bytes);
        }
        LayoutBuilder layout;
        const auto t = dim(chunk), d = dim(config.attention->head_dim),
                   qh = dim(config.attention->num_attention_heads), kh = dim(config.attention->num_key_value_heads);
        const auto query = layout.add_tensor(DType::BF16, {d, qh, t}, 256, "query");
        const auto key = layout.add_tensor(DType::BF16, {d, kh, t}, 256, "key");
        const auto value = layout.add_tensor(DType::BF16, {d, kh, t}, 256, "value");
        const auto gate = layout.add_tensor(DType::BF16, {d, qh, t}, 256, "gate");
        const auto residual = layout.add_tensor(DType::BF16, {dim(h), t}, 256, "residual");
        const auto cache = layout.add_tensor(DType::I32, {t}, 256, "cache positions");
        const auto rope = layout.add_tensor(DType::I32, {t,dim(rope_axes)}, 256, "RoPE positions");
        const auto ids = layout.add_tensor(DType::I32, {t}, 256, "token IDs");
        const auto hidden = layout.add_tensor(DType::BF16, {dim(h), t}, 256, "normalized hidden");
        const auto logits = layout.add_tensor(execution::target_logits_dtype(parameters->text.output_head), {dim(config.vocab_size), 1}, 256, "target logits");
        const auto table_row=layout.add_tensor(DType::I32,{1},256,"Query rank-local table row");
        const auto origin=layout.add_tensor(DType::I32,{1},256,"Query rank-local logical origin");
        const auto rank_bytes=layout.finish(256);
        gpu_bytes=multiply(rank_bytes,device.size());
        if (rank_bytes > limits.device_bytes || limits.extra_rank_storage.size()+1!=device.size())
            throw std::length_error("native Query stable GPU rank planes exceed admission");
        // All arithmetic and tier admission precede the first native allocation/work.
        DeviceSpan backing=limits.device_storage;
        if (backing.data) {
            if (backing.bytes<rank_bytes) throw std::length_error("native Query startup slab is smaller than its admitted planes");
        } else {
            if (device.size()!=1) throw std::logic_error("pipeline Query requires Program-owned startup slabs on every rank");
            stable = std::make_unique<DeviceArena>(addressable(rank_bytes));
            backing={stable->base(), stable->capacity()};
        }
        ranks.reserve(device.size());
        for (std::size_t rank=0;rank<device.size();++rank) {
            const auto slab=rank?limits.extra_rank_storage.at(rank-1):backing;
            if (!slab.data || slab.bytes<rank_bytes)
                throw std::length_error("native Query later stage lost its startup-admitted stable planes");
            ranks.push_back({{query.bind(slab),key.bind(slab),value.bind(slab),gate.bind(slab),
                             residual.bind(slab),cache.bind(slab),rope.bind(slab)},
                ids.bind(slab),hidden.bind(slab),logits.bind(slab),table_row.bind(slab),origin.bind(slab)});
        }
        staging = std::make_unique<PinnedHostBuffer>(addressable(pin_bytes));
        prepared.reserve(addressable(max_chunks));
        for (std::size_t rank=0;rank<attention_ranks;++rank)
            tensor_projection[rank].prepared.reserve(addressable(max_chunks));
        input = tape(0, residual_layout);
        ranges = {static_cast<std::int32_t>(identity.evaluation.begin), dim(identity.evaluation.end), 0, 0};
    }

    void validate_context(const execution::PrefillContext& c) const {
        const bool pipeline=device.size()>1 && c.execution.stages && !c.execution.stages->tensor_parallel &&
            parameters->text.rank_count==device.size();
        if (&c.execution.parameters != parameters || &c.execution.device != &device ||
            c.execution.stages!=stages ||
            (!pipeline && !tensor && (device.size()!=1 || c.execution.stages!=nullptr)) ||
            (tensor && (!stages || !stages->tensor_parallel || !parameters->text.tensor_parallel() ||
                parameters->text.rank_count!=device.size() || stages->tensor_parallel->shares.size()!=device.size() ||
                stages->tensor_parallel->shards.size()!=device.size() || !stages->tensor_parallel->exchange)) ||
            device.active_rank() != 0 || c.execution.work.active_rank() != 0 ||
            c.state_source_slot != source_slot || c.state_destination_slot != destination_slot ||
            c.execution.prefill_chunk < chunk)
            throw std::logic_error("native Query execution owner/rank or state binding changed");
        if (tensor && !tensor_projection.empty()) {
            const auto& tp=*stages->tensor_parallel;
            const auto group=config.attention->num_attention_heads/config.attention->num_key_value_heads;
            for (std::size_t rank=0;rank<tensor_projection.size();++rank) {
                const auto& saved=tensor_projection[rank];const auto& share=tp.shares.at(rank);
                const auto& local=tp.shards.at(rank);
                if (saved.query_begin!=share.kv_head_begin*group || saved.query_heads!=(share.kv_head_end-share.kv_head_begin)*group ||
                    saved.key_begin!=share.kv_head_begin || saved.key_heads!=share.kv_head_end-share.kv_head_begin ||
                    share.attention_positions || (saved.key_heads && (!local.attention ||
                        local.attention->num_attention_heads!=saved.query_heads ||
                        local.attention->num_key_value_heads!=saved.key_heads || local.attention->head_dim!=config.attention->head_dim)))
                    throw std::logic_error("native tensor Query partition changed after resource admission");
            }
        }
        execution::require_current_layer_query_eager(device.stream);
    }
    std::unique_ptr<kvmem::QueryProjectionTape> tape(std::uint32_t model_layer,
                                                   const kvmem::QueryProjectionLayout& layout) {
        if (use_disk) return std::make_unique<kvmem::QueryProjectionTape>(*activation_disk,*activation_metadata,max_chunks,identity,model_layer,layout);
        return std::make_unique<kvmem::QueryProjectionTape>(*activation_ram,*activation_metadata,max_chunks,identity,model_layer,layout);
    }
    std::size_t ordinal(std::uint64_t begin) const {
        const auto found=std::lower_bound(tiles.begin(),tiles.end(),begin,
            [](const InputTile& tile,std::uint64_t value){return tile.begin<value;});
        if (found==tiles.end() || found->begin!=begin)
            throw std::logic_error("native Query stage changed its frozen native tile boundary");
        return static_cast<std::size_t>(found-tiles.begin());
    }
    std::uint32_t rows() const { return tiles.at(ordinal(cursor)).count; }
    void original_rope(std::int32_t* destination,std::uint64_t begin,std::uint32_t n,std::uint32_t axis) const {
        if (prompt_input.prompt) std::copy_n(prompt_input.prompt->positions.data()+
            std::uint64_t(axis)*prompt_input.prompt->token_ids.size()+begin,n,destination);
        else for (std::uint32_t i=0;i<n;++i) destination[i]=static_cast<std::int32_t>(begin+i+rope_delta);
    }
    void copy_composed(std::uint64_t begin,std::uint32_t n,Tensor destination) const {
        if (!original_input || !original_input->complete() || !n || begin<identity.evaluation.begin ||
            begin>identity.evaluation.end || n>identity.evaluation.end-begin || device.active_rank()!=0 ||
            execution_workspace.active_rank()!=0 || !destination.data || destination.dtype!=DType::BF16 || destination.ne[0]!=config.hidden_size ||
            destination.ne[1]!=n || destination.ne[2]!=1 || destination.ne[3]!=1 ||
            !destination.is_contiguous() || destination.bytes()>pin_bytes)
            throw std::invalid_argument("native composed input read is outside its sealed admitted source");
        const auto d=reinterpret_cast<std::uintptr_t>(destination.data);
        const auto w=reinterpret_cast<std::uintptr_t>(execution_workspace.base());
        const bool aliases=d>=w?d-w<execution_workspace.capacity():w-d<destination.bytes();
        if (aliases) throw std::invalid_argument("composed input read requires stable storage outside native workspace");
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        original_input->read_rows(identity,0,Residual,begin,n,staging->data(),destination.bytes());
        CUDA_CHECK(cudaMemcpyAsync(destination.data,staging->data(),destination.bytes(),cudaMemcpyHostToDevice,device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }
    Tensor with_rows(Tensor t, std::uint32_t n, int axis = 1) const {
        auto shape = std::array{t.ne[0], t.ne[1], t.ne[2], t.ne[3]}; shape[axis] = dim(n);
        return Tensor(t.data, t.dtype, {shape[0], shape[1], shape[2], shape[3]});
    }
    execution::PreparedLayerQueryStorage storage(std::uint32_t n) const {
        const auto& capacity=ranks.at(device.active_rank()).capacity;
        return {with_rows(capacity.query,n,2), with_rows(capacity.key,n,2), with_rows(capacity.value,n,2),
                with_rows(capacity.gate,n,2), with_rows(capacity.residual,n),
                with_rows(capacity.cache_positions,n,0), with_rows(capacity.rope_positions,n,0)};
    }
    execution::PreparedLayerQueryStorage tensor_storage(std::size_t rank,std::uint32_t n) const {
        const auto& p=tensor_projection.at(rank);const auto& capacity=ranks.at(rank).capacity;
        const auto d=dim(config.attention->head_dim);
        return {Tensor(capacity.query.data,DType::BF16,{d,dim(p.query_heads),dim(n)}),
            Tensor(capacity.key.data,DType::BF16,{d,dim(p.key_heads),dim(n)}),
            Tensor(capacity.value.data,DType::BF16,{d,dim(p.key_heads),dim(n)}),
            Tensor(capacity.gate.data,DType::BF16,{d,dim(p.query_heads),dim(n)}),
            with_rows(capacity.residual,n),with_rows(capacity.cache_positions,n,0),
            with_rows(capacity.rope_positions,n,0)};
    }
    std::size_t offset(std::uint32_t id, std::uint32_t n) const {
        std::uint64_t at = 0;
        for (const auto& p : projected_layout.planes) {
            if (p.id == id) return addressable(at);
            at = add(at, multiply(p.row_stride,n));
        }
        throw std::logic_error("unknown native Query plane");
    }
    std::byte* host(std::uint32_t id, std::uint32_t n) const {
        return static_cast<std::byte*>(staging->data()) + offset(id,n);
    }
    std::byte* tensor_host(std::size_t rank,std::uint32_t id,std::uint32_t n) const {
        std::uint64_t at=0;
        for (const auto& plane:tensor_projection.at(rank).layout.planes) {
            if (plane.id==id) return static_cast<std::byte*>(staging->data())+
                addressable(add(tensor_projection[rank].staging_offset,at));
            at=add(at,multiply(plane.row_stride,n));
        }
        throw std::logic_error("unknown native tensor Query plane");
    }
    std::byte* tensor_extension() const {
        return static_cast<std::byte*>(staging->data())+addressable(tensor_staging_offset);
    }
    void transfer_planes(execution::PreparedLayerQueryStorage& storage,std::uint32_t n,
                         bool download,std::size_t rank=SIZE_MAX) const {
        Tensor* fixed[]{&storage.query,&storage.key,&storage.value,&storage.gate,&storage.residual,&storage.cache_positions};
        auto transfer=[&](std::uint32_t id,void* device_pointer,std::size_t bytes) {
            auto* cpu=rank==SIZE_MAX?host(id,n):tensor_host(rank,id,n);
            CUDA_CHECK(cudaMemcpyAsync(download?static_cast<void*>(cpu):device_pointer,
                download?device_pointer:static_cast<void*>(cpu),bytes,
                download?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,device.stream));
        };
        for (std::uint32_t id=0;id<6;++id) transfer(id,fixed[id]->data,fixed[id]->bytes());
        // A native [n,3] tensor is axis-major, while tape reads are by logical
        // token. Store each axis independently with its true stride4.
        for (std::uint32_t axis=0;axis<rope_axes;++axis)
            transfer(rope_plane(axis),static_cast<std::byte*>(storage.rope_positions.data)+std::size_t(axis)*n*4,std::size_t(n)*4);
    }
    void upload_positions(execution::PreparedLayerQueryStorage& storage,std::uint32_t n,std::size_t rank=SIZE_MAX) const {
        auto address=[&](std::uint32_t id){return rank==SIZE_MAX?host(id,n):tensor_host(rank,id,n);};
        auto* cache=reinterpret_cast<std::int32_t*>(address(CachePosition));
        for (std::uint32_t i=0;i<n;++i)
            cache[i]=static_cast<std::int32_t>(bindings.historical_tokens+cursor-identity.evaluation.begin+i);
        CUDA_CHECK(cudaMemcpyAsync(storage.cache_positions.data,cache,std::size_t(n)*4,cudaMemcpyHostToDevice,device.stream));
        for (std::uint32_t axis=0;axis<rope_axes;++axis) {
            auto* rope=reinterpret_cast<std::int32_t*>(address(rope_plane(axis)));
            original_rope(rope,cursor,n,axis);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(storage.rope_positions.data)+std::size_t(axis)*n*4,
                rope,std::size_t(n)*4,cudaMemcpyHostToDevice,device.stream));
        }
    }
    void bind(execution::PrefillContext& c, execution::TextContext& card, std::span<const TokenId> public_input,
              std::uint32_t n, bool continuing_gdn = false) {
        if (identity.evaluation.end > public_input.size()) throw std::invalid_argument("native Query public input changed extent");
        auto& rank=ranks.at(device.active_rank());
        auto ids = with_rows(rank.ids,n,0);
        CUDA_CHECK(cudaMemcpyAsync(ids.data,public_input.data()+cursor,ids.bytes(),cudaMemcpyHostToDevice,device.stream));
        card.set_memory_statistics(c.execution.memory_statistics);
        card.set_current_layer_query_boundary(bindings.attention_boundary);
        card.set_linear_state_slots(continuing_gdn ? destination_slot : source_slot,destination_slot);
        card.set_gdn_state_action(execution::GdnStateAction::UpdateInPlace,nullptr);
        card.set_expert_runtime(c.execution.experts);
        card.set_rope_yarn(c.execution.rope_yarn);
        card.set_fast_prefill_kernel(c.execution.fast_prefill_kernel);
        if (c.execution.memory_statistics) {
            auto& statistics = *c.execution.memory_statistics;
            const auto& shard=statistics.ranks.at(device.active_rank());
            if (statistics.ranks.size()!=device.size() || (!tensor && shard.key_offset) ||
                statistics.key_width!=config.attention->key_width() || statistics.layers!=config.full_attention_layers)
                throw std::logic_error("native Query statistics are not owned by the pipeline stage");
            if (tensor) {
                const auto& own=tensor_projection.at(device.active_rank());
                const auto d=config.attention->head_dim;
                if (shard.key_offset!=own.key_begin*d || shard.query_offset!=own.query_begin*d ||
                    (own.key_heads && (!shard.key_sums.data || shard.key_sums.ne[0]!=own.key_heads*d ||
                        shard.first_layer!=0 || shard.key_sums.ne[2]!=config.full_attention_layers)) ||
                    (!own.key_heads && shard.key_sums.data))
                    throw std::logic_error("native tensor Query statistics changed its actual head ownership");
            }
            if (shard.ranges.data)
                CUDA_CHECK(cudaMemcpyAsync(shard.ranges.data,ranges.data(),sizeof(ranges),cudaMemcpyHostToDevice,device.stream));
        }
        card.query_statistics(ids,static_cast<std::uint32_t>(cursor),rank.origin);
        // Only the scalar row index crosses ranks. The native table matrix is
        // already a distinct device copy on each attention-bearing stage.
        std::int32_t row=tensor_table_row;
        if (!tensor || !tensor_table_valid) {
            DeviceBinding head(device.rank(0).device);
            CUDA_CHECK(cudaMemcpyAsync(&row,c.execution.io.text_kv_table_row.data,4,cudaMemcpyDeviceToHost,device.stream_for_rank(0)));
            CUDA_CHECK(cudaStreamSynchronize(device.stream_for_rank(0)));
            if (tensor) {tensor_table_row=row;tensor_table_valid=true;}
        }
        { DeviceBinding destination(device.device);
          // Kernel launch captures this scalar by value. A borrowed pinned
          // cache-position staging word would be overwritten by project/read
          // before an asynchronous H2D control copy necessarily consumed it.
          ops::set_i32_scalar(rank.table_row,row,device.stream); }
    }
    void read_residual(std::uint32_t n) {
        auto residual = with_rows(ranks.at(device.active_rank()).capacity.residual,n);
        auto* host=tensor?tensor_host(device.active_rank(),Residual,n):static_cast<std::byte*>(staging->data());
        input->read_rows(identity,input->model_layer(),Residual,cursor,n,host,residual.bytes());
        CUDA_CHECK(cudaMemcpyAsync(residual.data,host,residual.bytes(),cudaMemcpyHostToDevice,device.stream));
    }
    void append_residual(kvmem::QueryProjectionTape& target,std::uint32_t n) {
        auto residual = with_rows(ranks.at(device.active_rank()).capacity.residual,n);
        CUDA_CHECK(cudaMemcpyAsync(staging->data(),residual.data,residual.bytes(),cudaMemcpyDeviceToHost,device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        target.append(identity,target.model_layer(),cursor,n,{{Residual,staging->data(),residual.bytes()}});
    }
    void finish_layer() {
        output->finish(identity,output->model_layer());
        input = std::move(output);
        if (!prompt_input.retain_for_mtp) original_input.reset();
        projection.reset(); prepared.clear();
        for (auto& rank:tensor_projection) {rank.tape.reset();rank.prepared.clear();}
        ++layer; cursor=identity.evaluation.begin;
        stage=layer==config.layer_types.size()?NativeQueryRunnerStage::FinalNorm:NativeQueryRunnerStage::BeginLayer;
    }
    template<class Function>
    void on_tensor_rank(execution::PrefillContext& c,std::span<const TokenId> public_input,
        std::uint32_t n,std::size_t rank,Tensor* partial,Function&& function,bool continuing_gdn=false) {
        ScopedDeviceRank device_rank(device,rank);ScopedArenaRank arena_rank(c.execution.work,rank);
        execution::TextContext card(c.execution.device,c.execution.parameters,c.execution.work,
            c.text_kv,c.execution.linear_attention,c.execution.io,c.execution.prefill_hidden,
            c.execution.prefill_chunk,static_cast<std::uint32_t>(identity.evaluation.begin),{},&c.text_cache,nullptr);
        card.set_stage_runtime(stages);
        auto tensor_rank=card.query_tensor_scope(static_cast<std::uint32_t>(rank),partial);
        bind(c,card,public_input,n,continuing_gdn);
        function(card);
    }
    void tensor_project(execution::PrefillContext& c,std::span<const TokenId> public_input,std::uint32_t n) {
        const auto global_width=config.attention->query_width();
        auto* complete_query=tensor_extension();
        std::memset(complete_query,0,addressable(multiply(multiply(global_width,2),n)));
        for (std::size_t rank=0;rank<attention_ranks;++rank) {
            on_tensor_rank(c,public_input,n,rank,nullptr,[&](execution::TextContext& card) {
                read_residual(n);auto storage=tensor_storage(rank,n);
                upload_positions(storage,n,rank);
                auto saved=std::make_unique<execution::PreparedLayerQuery>(
                    execution::CurrentLayerQueryIdentity{layer,attention,static_cast<std::uint32_t>(rank)},storage);
                card.project_query_attention(storage.residual,storage.cache_positions,storage.rope_positions,*saved);
                transfer_planes(storage,n,true,rank);
                const auto buckets=static_cast<std::uint32_t>((cursor%mean_block+n+mean_block-1)/mean_block);
                const auto& layout=tensor_projection[rank].layout;
                std::memset(tensor_host(rank,KeySum,n),0,addressable(multiply(layout.planes.back().row_stride,n)));
                if (c.execution.memory_statistics) {
                    const auto& local=c.execution.memory_statistics->ranks.at(rank);
                    if (buckets>std::uint32_t(local.key_sums.ne[1]) || attention>=std::uint32_t(local.key_sums.ne[2]))
                        throw std::length_error("native tensor Query exact sum buckets exceed their admitted shard");
                    auto sums=local.key_sums.slice(2,dim(attention+1)-1,1).slice(1,0,dim(buckets));
                    CUDA_CHECK(cudaMemcpyAsync(tensor_host(rank,KeySum,n),sums.data,sums.bytes(),cudaMemcpyDeviceToHost,device.stream));
                }
                tensor_projection[rank].prepared.push_back(std::move(saved));
            });
        }
        // Every rank has its own admitted pinned region. All native projections
        // can run before Host readback drains them, without reusing an in-flight
        // H2D/D2H source belonging to another device.
        for (std::size_t rank=0;rank<attention_ranks;++rank) {
            ScopedDeviceRank device_rank(device,rank);CUDA_CHECK(cudaStreamSynchronize(device.stream));
            const auto& layout=tensor_projection[rank].layout;
            std::vector<kvmem::QueryProjectionPlaneBytes> bytes;
            for (const auto& plane:layout.planes)
                bytes.push_back({plane.id,tensor_host(rank,plane.id,n),addressable(multiply(plane.row_stride,n))});
            tensor_projection[rank].tape->append(identity,layer,cursor,n,bytes);
            // These exact represented Q bytes were already copied for the
            // required native activation tape. Stitch head ranges without
            // float conversion, a rank average, or another projection.
            const auto local_width=std::uint64_t(tensor_projection[rank].query_heads)*config.attention->head_dim;
            const auto first=std::uint64_t(tensor_projection[rank].query_begin)*config.attention->head_dim;
            for (std::uint32_t row=0;row<n;++row)
                std::memcpy(complete_query+addressable(multiply(add(multiply(row,global_width),first),2)),
                    tensor_host(rank,Query,n)+addressable(multiply(multiply(row,local_width),2)),addressable(multiply(local_width,2)));
        }
        // The gate plane is stable and distinct from every local Q plane. Its
        // original native bytes are on the rank0 tape and are reloaded before
        // consumption, exactly as between ordinary projection chunks.
        auto query=with_rows(ranks.front().capacity.gate,n,2);
        CUDA_CHECK(cudaMemcpyAsync(query.data,complete_query,query.bytes(),cudaMemcpyHostToDevice,device.stream));
        kvmem::NativeCurrentLayerQuery full{query.data,query.bytes(),attention,n,
            config.attention->num_attention_heads,config.attention->num_key_value_heads,config.attention->head_dim,
            bindings.attention_scale,kvmem::NativeQueryScalar::BFloat16,
            std::size_t(global_width)*2,std::size_t(config.attention->head_dim)*2,2};
        request.projected_native(identity,cursor,full,bindings.score);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }
    template<class Share>
    void tensor_exchange(execution::PrefillContext& c,std::span<const TokenId> public_input,
        std::uint32_t n,std::size_t contributors,Share&& share,bool continuing_gdn=false) {
        auto& exchange=*stages->tensor_parallel->exchange;
        const auto slot=exchange_slot;exchange_slot^=1U;
        const auto values=multiply(config.hidden_size,n),bytes=multiply(values,sizeof(float));
        if (!contributors || contributors>device.size() || bytes>exchange.slot_bytes())
            throw std::length_error("native tensor Query mixer exceeds its admitted exchange");
        // Preserve run_tensor_parallel's exact publish/reduce/complete order.
        for (std::size_t rank=0;rank<device.size();++rank) {
            Tensor partial(exchange.partial(rank,slot),DType::FP32,{dim(config.hidden_size),dim(n)});
            on_tensor_rank(c,public_input,n,rank,rank<contributors?&partial:nullptr,
                [&](execution::TextContext& card) {
                    share(rank,card,rank<contributors);
                    auto residual=with_rows(ranks.at(rank).capacity.residual,n);
                    exchange.publish(rank,slot,rank<contributors?addressable(bytes):0,residual.data,
                        device.stream,TensorParallelSum::AddBf16,{},stages->tensor_parallel->prompt_partials);
                },continuing_gdn);
        }
        for (std::size_t rank=0;rank<device.size();++rank) {
            ScopedDeviceRank device_rank(device,rank);
            auto residual=with_rows(ranks.at(rank).capacity.residual,n);
            exchange.reduce(rank,slot,residual.data,static_cast<std::int64_t>(values),contributors,
                device.stream,TensorParallelSum::AddBf16,{},stages->tensor_parallel->prompt_partials);
        }
        for (std::size_t rank=0;rank<device.size();++rank) {
            ScopedDeviceRank device_rank(device,rank);
            auto residual=with_rows(ranks.at(rank).capacity.residual,n);
            exchange.complete(rank,slot,residual.data,static_cast<std::int64_t>(values),device.stream,
                TensorParallelSum::AddBf16,{},stages->tensor_parallel->prompt_partials);
        }
    }
    void tensor_chunk(execution::PrefillContext& c,std::span<const TokenId> public_input,
        std::uint32_t n,bool full) {
        const auto buckets=static_cast<std::uint32_t>((cursor%mean_block+n+mean_block-1)/mean_block);
        auto* complete_sums=tensor_extension();
        if (full) std::memset(complete_sums,0,addressable(multiply(multiply(buckets,config.attention->key_width()),4)));
        tensor_exchange(c,public_input,n,full?attention_ranks:device.size(),
            [&](std::size_t rank,execution::TextContext& card,bool contributes) {
                if (!full || !contributes) {
                    read_residual(n);
                    if (!full) {auto residual=with_rows(ranks.at(rank).capacity.residual,n);card.query_gdn_mixer(layer,residual);}
                    return;
                }
                auto storage=tensor_storage(rank,n);auto& projection=tensor_projection.at(rank);
                for (const auto& plane:projection.layout.planes)
                    projection.tape->read_rows(identity,layer,plane.id,cursor,n,tensor_host(rank,plane.id,n),addressable(multiply(plane.row_stride,n)));
                transfer_planes(storage,n,false,rank);
                const auto width=std::uint64_t(projection.key_heads)*config.attention->head_dim;
                const auto first=std::uint64_t(projection.key_begin)*config.attention->head_dim;
                for (std::uint32_t bucket=0;bucket<buckets;++bucket)
                    std::memcpy(complete_sums+addressable(multiply(add(multiply(bucket,config.attention->key_width()),first),4)),
                        tensor_host(rank,KeySum,n)+addressable(multiply(multiply(bucket,width),4)),addressable(multiply(width,4)));
                auto& saved=*projection.prepared.at(ordinal(cursor));
                const auto live=static_cast<std::uint32_t>(bindings.historical_tokens+cursor-identity.evaluation.begin+n);
                card.consume_query_attention(saved,ranks.at(rank).table_row,{live,live,c.execution.fast_prefill_kernel,false,true});
            },!full && cursor!=identity.evaluation.begin);
        tensor_exchange(c,public_input,n,device.size(),[&](std::size_t rank,execution::TextContext& card,bool) {
            auto residual=with_rows(ranks.at(rank).capacity.residual,n);card.query_post_mixer(layer,residual);
        });
        device.synchronize();
        auto residual=with_rows(ranks.front().capacity.residual,n);
        if (bindings.layer_output) bindings.layer_output(layer,cursor,residual,device.stream);
        append_residual(*output,n);
        if (full) {
            if (bindings.commit_mean) bindings.commit_mean(attention,cursor,n,
                {reinterpret_cast<const float*>(complete_sums),addressable(multiply(buckets,config.attention->key_width()))});
            request.attended(identity,cursor,n);
        }
    }
    void project(execution::PrefillContext& c, execution::TextContext& card, std::uint32_t n) {
        read_residual(n);
        auto s=storage(n);
        upload_positions(s,n);
        auto saved=std::make_unique<execution::PreparedLayerQuery>(execution::CurrentLayerQueryIdentity{layer,attention,
            static_cast<std::uint32_t>(device.active_rank())},s);
        card.project_query_attention(s.residual,s.cache_positions,s.rope_positions,*saved);
        kvmem::NativeCurrentLayerQuery q{s.query.data,s.query.bytes(),attention,n,
            config.attention->num_attention_heads,config.attention->num_key_value_heads,config.attention->head_dim,
            bindings.attention_scale,kvmem::NativeQueryScalar::BFloat16,
            std::size_t(config.attention->query_width())*2,std::size_t(config.attention->head_dim)*2,2};
        request.projected_native(identity,cursor,q,bindings.score);
        transfer_planes(s,n,true);
        const auto buckets=static_cast<std::uint32_t>((cursor%mean_block+n+mean_block-1)/mean_block);
        std::memset(host(KeySum,n),0,addressable(multiply(projected_layout.planes.back().row_stride,n)));
        if (c.execution.memory_statistics) {
            const auto& shard=c.execution.memory_statistics->ranks.at(device.active_rank());
            if (buckets>std::uint32_t(shard.key_sums.ne[1])) throw std::length_error("native Query key sums exceed planned buckets");
            if (attention<shard.first_layer || attention-shard.first_layer>=std::uint32_t(shard.key_sums.ne[2]))
                throw std::logic_error("native Query exact key sums are owned by another stage");
            auto sums=shard.key_sums.slice(2,dim(attention-shard.first_layer+1)-1,1).slice(1,0,dim(buckets));
            CUDA_CHECK(cudaMemcpyAsync(host(KeySum,n),sums.data,sums.bytes(),cudaMemcpyDeviceToHost,device.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::vector<kvmem::QueryProjectionPlaneBytes> values;
        for (const auto& p:projected_layout.planes)
            values.push_back({p.id,host(p.id,n),addressable(multiply(p.row_stride,n))});
        projection->append(identity,layer,cursor,n,values);
        prepared.push_back(std::move(saved));
    }
    void consume(execution::PrefillContext& c, execution::TextContext& card, std::uint32_t n) {
        auto s=storage(n);
        for (const auto& p:projected_layout.planes)
            projection->read_rows(identity,layer,p.id,cursor,n,host(p.id,n),addressable(multiply(p.row_stride,n)));
        transfer_planes(s,n,false);
        auto& saved=*prepared.at(ordinal(cursor));
        const auto live=static_cast<std::uint32_t>(bindings.historical_tokens+cursor-identity.evaluation.begin+n);
        card.consume_query_attention(saved,ranks.at(device.active_rank()).table_row,{live,live,c.execution.fast_prefill_kernel,false,true});
        card.query_post_mixer(layer,s.residual);
        if (bindings.layer_output) bindings.layer_output(layer,cursor,s.residual,device.stream);
        // Preserve statistics while append_residual reuses the beginning of the
        // staging buffer; the native sum plane follows every residual byte.
        append_residual(*output,n);
        if (bindings.commit_mean) {
            const auto buckets=static_cast<std::uint32_t>((cursor%mean_block+n+mean_block-1)/mean_block);
            bindings.commit_mean(attention,cursor,n,{reinterpret_cast<const float*>(host(KeySum,n)),
                addressable(multiply(buckets,config.attention->key_width()))});
        }
        request.attended(identity,cursor,n);
    }
};

NativeLayerwiseQueryExecution::NativeLayerwiseQueryExecution(execution::PrefillContext& c,
    kvmem::LayerwiseQueryRequest& r,NativeQueryActivationLimits l,NativeQueryRunnerBindings b,std::int32_t delta)
    :NativeLayerwiseQueryExecution(c,r,std::move(l),std::move(b),delta,{}) {}
NativeLayerwiseQueryExecution::NativeLayerwiseQueryExecution(execution::PrefillContext& c,
    kvmem::LayerwiseQueryRequest& r,NativeQueryActivationLimits l,NativeQueryRunnerBindings b,std::int32_t delta,NativeQueryPromptInput source)
    : impl_(std::make_unique<Impl>(c,r,std::move(l),std::move(b),delta,source)) {}
NativeLayerwiseQueryExecution::~NativeLayerwiseQueryExecution() { if (!complete()) abort(); }
NativeQueryRunnerStep NativeLayerwiseQueryExecution::advance(execution::PrefillContext& c,
                                                            std::span<const TokenId> public_input) {
    auto& p=*impl_;
    if (p.stage==NativeQueryRunnerStage::Complete || p.stage==NativeQueryRunnerStage::Aborted)
        throw std::logic_error("native Query execution is already closed");
    p.validate_context(c);
    p.tensor_table_valid=false;
    DeviceBinding binding(p.device.device);
    try {
        if (!p.took_landing_events) {
            // Consume borrowed landing events immediately; a cache poll may
            // release their host container after this finite advance returns.
            if (c.take_layer_ready) for (auto event:c.take_layer_ready())
                CUDA_CHECK(cudaStreamWaitEvent(p.device.stream,event,0));
            p.took_landing_events=true;
        }
        const auto prior=p.stage;
        const auto prior_layer=p.layer;
        if (prior==NativeQueryRunnerStage::BeginLayer) {
            p.output=p.tape(p.layer+1,p.residual_layout);
            if (p.config.layer_types[p.layer]==MixerKind::FullAttention) {
                p.attention=p.config.compact_layer_indices[p.layer];
                if (p.tensor) {
                    for (std::size_t rank=0;rank<p.attention_ranks;++rank)
                        p.tensor_projection[rank].tape=p.tape(p.layer,p.tensor_projection[rank].layout);
                } else p.projection=p.tape(p.layer,p.projected_layout);
                p.request.begin_layer(p.identity,p.layer);
                p.stage=NativeQueryRunnerStage::Projection;
            } else p.stage=NativeQueryRunnerStage::Gdn;
            return {prior,p.layer,p.cursor,0};
        }
        if (p.tensor && (prior==NativeQueryRunnerStage::Projection || prior==NativeQueryRunnerStage::Consumption ||
            prior==NativeQueryRunnerStage::Gdn)) {
            const auto n=p.rows();const auto begin=p.cursor;
            if (prior==NativeQueryRunnerStage::Projection) p.tensor_project(c,public_input,n);
            else p.tensor_chunk(c,public_input,n,prior==NativeQueryRunnerStage::Consumption);
            p.cursor+=n;
            if (p.cursor==p.identity.evaluation.end) {
                if (prior==NativeQueryRunnerStage::Projection) {
                    for (std::size_t rank=0;rank<p.attention_ranks;++rank)
                        p.tensor_projection[rank].tape->finish(p.identity,p.layer);
                    // FFN-only ranks still need the canonical input when the
                    // complete head projection has finished. Its coexistence
                    // with all projections and the output was admitted above.
                    p.stage=NativeQueryRunnerStage::Restore;
                } else {
                    if (prior==NativeQueryRunnerStage::Consumption) p.request.complete_layer(p.identity);
                    p.finish_layer();
                }
            }
            return {prior,prior_layer,begin,n};
        }
        if (prior==NativeQueryRunnerStage::Restore) {
            const auto& plan=p.request.prepare_restore(p.identity);
            auto view=p.bindings.restore(p.layer,plan);
            if (view.visible_tokens!=p.bindings.historical_tokens)
                throw std::logic_error("native Query layer restore changed admitted physical history extent");
            p.request.restored(p.identity,view);
            p.cursor=p.identity.evaluation.begin;p.stage=NativeQueryRunnerStage::Consumption;
            return {prior,p.layer,p.cursor,0};
        }
        const auto rank=(prior==NativeQueryRunnerStage::Embedding || prior==NativeQueryRunnerStage::FinalNorm)
            ? std::size_t(0):p.parameters->text.layers.at(p.layer).rank;
        ScopedDeviceRank rank_guard(p.device,rank);
        ScopedArenaRank arena_guard(c.execution.work,rank);
        auto& storage=p.ranks.at(rank);
        execution::TextContext card(c.execution.device,c.execution.parameters,c.execution.work,
            c.text_kv,c.execution.linear_attention,c.execution.io,c.execution.prefill_hidden,
            c.execution.prefill_chunk,static_cast<std::uint32_t>(p.identity.evaluation.begin),{},&c.text_cache,nullptr);
        card.set_stage_runtime(c.execution.stages);
        const auto n=p.rows();
        const auto begin=p.cursor;
        p.bind(c,card,public_input,n,prior==NativeQueryRunnerStage::Gdn && begin!=p.identity.evaluation.begin);
        if (prior==NativeQueryRunnerStage::Embedding) {
            auto residual=p.with_rows(storage.capacity.residual,n),ids=p.with_rows(storage.ids,n,0);
            if (p.prompt_input.vision)
                card.query_embed_multimodal(ids,residual,*p.prompt_input.prompt,*p.prompt_input.vision,static_cast<std::uint32_t>(begin));
            else card.query_embed(ids,residual);
            p.append_residual(*p.input,n);
        } else if (prior==NativeQueryRunnerStage::Projection) p.project(c,card,n);
        else if (prior==NativeQueryRunnerStage::Consumption) p.consume(c,card,n);
        else if (prior==NativeQueryRunnerStage::Gdn) {
            p.read_residual(n);auto residual=p.with_rows(storage.capacity.residual,n);
            card.query_gdn_mixer(p.layer,residual);card.query_post_mixer(p.layer,residual);
            if (p.bindings.layer_output) p.bindings.layer_output(p.layer,p.cursor,residual,p.device.stream);
            p.append_residual(*p.output,n);
        } else if (prior==NativeQueryRunnerStage::FinalNorm) {
            p.read_residual(n);auto residual=p.with_rows(storage.capacity.residual,n),hidden=p.with_rows(storage.hidden,n);
            card.query_final_norm(residual,hidden);
            if (begin+n==p.identity.evaluation.end) {
                p.tail=Tensor(static_cast<std::byte*>(hidden.data)+
                    std::size_t(p.config.hidden_size)*2*(n-1),DType::BF16,{dim(p.config.hidden_size),1});
                card.query_head(p.tail,storage.logits);
            }
            CUDA_CHECK(cudaStreamSynchronize(p.device.stream));
            if (p.bindings.final_hidden) {
                const auto* logits=begin+n==p.identity.evaluation.end ? &storage.logits : nullptr;
                p.bindings.final_hidden(begin,hidden,logits);
                CUDA_CHECK(cudaStreamSynchronize(p.device.stream));
            }
        }
        p.cursor+=n;
        if (p.cursor==p.identity.evaluation.end) {
            if (prior==NativeQueryRunnerStage::Embedding) {
                p.input->finish(p.identity,p.input->model_layer());
                if (p.prompt_input.prompt) p.original_input=p.input;
                p.cursor=p.identity.evaluation.begin;
                p.stage=NativeQueryRunnerStage::BeginLayer;
            } else if (prior==NativeQueryRunnerStage::Projection) {
                p.projection->finish(p.identity,p.layer);p.input.reset();
                if (!p.prompt_input.retain_for_mtp) p.original_input.reset();
                p.stage=NativeQueryRunnerStage::Restore;
            } else if (prior==NativeQueryRunnerStage::Consumption) {
                p.request.complete_layer(p.identity);p.finish_layer();
            } else if (prior==NativeQueryRunnerStage::Gdn) p.finish_layer();
            else if (prior==NativeQueryRunnerStage::FinalNorm) {
                p.input.reset();p.original_input.reset();p.stage=NativeQueryRunnerStage::Complete;
            }
        }
        return {prior,prior_layer,begin,n};
    } catch (...) { abort(); throw; }
}
NativeQueryRunnerStage NativeLayerwiseQueryExecution::stage() const noexcept { return impl_->stage; }
bool NativeLayerwiseQueryExecution::complete() const noexcept { return stage()==NativeQueryRunnerStage::Complete; }
bool NativeLayerwiseQueryExecution::input_ready() const noexcept {
    const auto& p=*impl_;return p.original_input && p.original_input->complete();
}
bool NativeLayerwiseQueryExecution::has_composed_input() const noexcept {return bool(impl_->prompt_input.prompt);}
bool NativeLayerwiseQueryExecution::composed_input_matches(const kvmem::LayerwiseQueryIdentity& value,
    const PreparedPromptData& prompt) const noexcept {
    const auto& p=*impl_;const auto& own=p.identity;
    return p.prompt_input.prompt==&prompt && own.history==value.history && own.request==value.request &&
        own.evaluation.begin==value.evaluation.begin && own.evaluation.end==value.evaluation.end &&
        own.query.begin==value.query.begin && own.query.end==value.query.end;
}
std::uint32_t NativeLayerwiseQueryExecution::input_tile_rows(std::uint64_t begin) const {
    return impl_->tiles.at(impl_->ordinal(begin)).count;
}
void NativeLayerwiseQueryExecution::copy_composed_embeddings(std::uint64_t begin,std::uint32_t rows,Tensor destination) const {
    impl_->copy_composed(begin,rows,destination);
}
Tensor NativeLayerwiseQueryExecution::composed_probe_embeddings(std::uint64_t begin,std::uint32_t rows) const {
    auto& p=*impl_;
    if (!input_ready() || p.stage!=NativeQueryRunnerStage::BeginLayer || p.layer!=0 ||
        rows!=input_tile_rows(begin) || p.device.active_rank()!=0)
        throw std::logic_error("private composed probe is outside the frozen input-only phase");
    auto result=p.with_rows(p.ranks.front().capacity.residual,rows);
    p.copy_composed(begin,rows,result);return result;
}
Tensor NativeLayerwiseQueryExecution::tail_hidden() const {
    if (!complete()) throw std::logic_error("native Query final hidden is not complete");
    return impl_->tail;
}
Tensor NativeLayerwiseQueryExecution::logits() const {
    if (!complete()) throw std::logic_error("native Query target head is not complete");
    return impl_->ranks.front().logits;
}
std::uint64_t NativeLayerwiseQueryExecution::activation_tape_peak_bytes() const noexcept { return impl_->tape_peak; }
std::uint64_t NativeLayerwiseQueryExecution::staging_bytes() const noexcept { return impl_->pin_bytes; }
std::uint64_t NativeLayerwiseQueryExecution::device_bytes() const noexcept { return impl_->gpu_bytes; }
bool NativeLayerwiseQueryExecution::disk_tapes() const noexcept { return impl_->use_disk; }
Tensor NativeLayerwiseQueryExecution::tensor_probe_query() const {
    const auto& p=*impl_;
    if (!p.tensor || !((p.stage==NativeQueryRunnerStage::Embedding && p.cursor==p.identity.evaluation.begin) ||
        (p.stage==NativeQueryRunnerStage::BeginLayer && p.layer==0 && p.cursor==p.identity.evaluation.begin)))
        throw std::logic_error("native tensor probe storage is unavailable after Query execution begins");
    return p.ranks.front().capacity.query;
}
std::span<std::byte> NativeLayerwiseQueryExecution::tensor_probe_staging() const {
    (void)tensor_probe_query();
    auto& p=*impl_;
    return {static_cast<std::byte*>(p.staging->data())+p.tensor_staging_offset,
        addressable(p.pin_bytes-p.tensor_staging_offset)};
}
void NativeLayerwiseQueryExecution::abort() noexcept {
    auto& p=*impl_;
    if (p.stage==NativeQueryRunnerStage::Complete || p.stage==NativeQueryRunnerStage::Aborted) return;
    try { p.device.synchronize(); } catch (...) {}
    p.request.abort();p.input.reset();p.output.reset();p.original_input.reset();p.projection.reset();p.prepared.clear();
    for (auto& rank:p.tensor_projection) {rank.tape.reset();rank.prepared.clear();}
    p.stage=NativeQueryRunnerStage::Aborted;
}
} // namespace ninfer::models::qwen3_5::detail
