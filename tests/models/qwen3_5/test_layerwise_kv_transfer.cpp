#include "cuda_availability.h"
#include "models/qwen3_5/program/storage/layerwise_kv_transfer.h"
#include "models/qwen3_5/program/storage/layerwise_kv_state.h"
#include "kvmem/spill_io.hpp"
#include <array>
#include <cstring>
#include <filesystem>
#include <iostream>

using namespace ninfer;
namespace store=ninfer::models::qwen3_5::detail;
namespace {
void check(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F&& f,const char* message) {
    bool rejected=false;try { f(); } catch (const std::exception&) { rejected=true; }check(rejected,message);
}

void qualify(DeviceContext& device,PagedKVPlaneOrder order) {
    LayoutBuilder builder;DeviceKVPagePoolSpec spec;
    spec.page_group_count=8;spec.geometry.page_tokens=64;spec.geometry.device_plane_order=order;
    for (int layer=0;layer<2;++layer) {
        spec.geometry.planes.push_back({DType::I8,8,2});
        spec.geometry.planes.push_back({DType::I8,8,2});
        spec.geometry.planes.push_back({DType::FP16,1,2});
        spec.geometry.planes.push_back({DType::FP16,1,2});
    }
    const auto page_layout=plan_device_kv_page_pool(builder,spec);
    const auto table_layout=plan_kv_execution_tables(builder,{4,2});
    DeviceArena arena(builder.finish(256));const DeviceSpan backing{arena.base(),arena.capacity()};
    DeviceKVPagePool pool(backing,page_layout);KVExecutionTablePool tables(backing,table_layout,pool);
    store::LogicalKVPageStore pages(pool,16);store::KVAddressSpaceStore addresses(pages,tables,4,4);
    const auto address=addresses.create_active(2,0,device.stream);check(bool(address),"cold stripe address admission failed");
    addresses.ensure_mapped_to_tokens(*address,64,device.stream);addresses.commit_frontier(*address,64);
    const auto host=plan_host_kv_page_layout(pool.geometry());PinnedHostBuffer staging(host.page_stride),read(host.page_stride);
    kvmem::MemoryDescriptor descriptor;
    descriptor.identity={"ninfer-cold-stripe-fixture","native-v1","two-layers","state-v1"};
    descriptor.layout={"native-i8-fp16-scales",1,64,host.page_stride,256,{}};
    const std::array kinds{kvmem::PayloadPlaneKind::Key,kvmem::PayloadPlaneKind::Value,
        kvmem::PayloadPlaneKind::KeyScale,kvmem::PayloadPlaneKind::ValueScale};
    for (std::size_t p=0;p<host.planes.size();++p)
        descriptor.layout.planes.push_back({p<4?3u:7u,kinds[p%4],host.planes[p].offset,
            host.planes[p].page_payload_bytes,256,0,0,0,2});
    descriptor.capabilities={64,4096,true,true,true,true,true,true};descriptor.validate();
    kvmem::MemorySnapshot source;source.stamp={true,{19,2},7,4,192,11};source.resident={0};
    for (std::uint64_t i=0;i<3;++i) source.blocks.push_back({{{19,2},i,i*64,64,1,1},1});
    auto spill=std::make_shared<kvmem::SpillFile>(std::filesystem::current_path(),3*host.page_stride);
    kvmem::HostKvStorage storage(host.page_stride,spill);
    std::vector<kvmem::HostKvRecord> records;std::array<std::vector<std::byte>,3> expected;
    store::NativeFrozenLayerArchive archive{descriptor,source,{}};
    for (std::size_t record=0;record<3;++record) {
        auto& bytes=expected[record];bytes.resize(host.page_stride);
        for (std::size_t plane=0;plane<host.planes.size();++plane)
            for (std::size_t d=0;d<host.planes[plane].page_payload_bytes;++d)
                bytes[host.planes[plane].offset+d]=std::byte((record*71+plane*29+d*7+3)%251);
        records.push_back(storage.allocate(bytes.size(),bytes.data()));records.back().seal();
        archive.records.push_back(records.back().source());
    }
    storage.trim(0);check(storage.charged_bytes()==0,"cold archive did not evict native records");
    const auto disk_before=storage.disk_bytes();
    std::memcpy(staging.data(),expected[0].data(),host.page_stride);
    const std::array input{static_cast<const std::byte*>(staging.data())};
    const std::array original{addresses.physical_page(*address,0)};
    pool.copy_from_host_records(input,{},original,host,device.stream);device.synchronize();
    const auto checkpoint=addresses.create_inactive();check(bool(checkpoint),"cold stripe checkpoint admission failed");
    auto snapshot=addresses.prepare_active_snapshot(*address,*checkpoint,64);
    addresses.commit_active_snapshot(std::move(snapshot),device.stream);device.synchronize();
    kvmem::LayerwiseMemoryCatalog catalog(descriptor,{{3,source},{7,source}});
    const kvmem::MemoryBudget budget{64,0,128,3*host.page_stride};
    const auto first=catalog.plan_layer({3,source.stamp,{1},{},budget});
    const auto second=catalog.plan_layer({7,source.stamp,{2},{},budget});
    const auto read_page=[&](DeviceKVPageHandle page) {
        std::memset(read.data(),0,read.size());const std::array sources{page};
        const std::array outputs{static_cast<std::byte*>(read.data())};
        pool.copy_to_host_records(sources,outputs,{},host,device.stream);device.synchronize();
        const auto* begin=static_cast<const std::byte*>(read.data());return std::vector<std::byte>(begin,begin+read.size());
    };
    rejects([&]{store::restore_native_layer_stripe(archive,source,first,pool,addresses,*checkpoint,device,
        RankStreams::compute(device),staging);},"accepted shared destination permitted a stripe write");
    {
        store::KVLayerStripeWrite transaction(addresses,*checkpoint,0,1,device,RankStreams::compute(device));
        transaction.copy_native_pages();transaction.commit_unpublished_destination();
    }
    const auto destination=addresses.physical_page(*checkpoint,0);
    auto stale=source;++stale.stamp.history_revision;
    rejects([&]{store::restore_native_layer_stripe(archive,stale,first,pool,addresses,*checkpoint,device,
        RankStreams::compute(device),staging);},"stale canonical identity permitted a stripe write");
    PinnedHostBuffer short_staging(first.payload.packed_bytes()-1);
    rejects([&]{store::restore_native_layer_stripe(archive,source,first,pool,addresses,*checkpoint,device,
        RankStreams::compute(device),short_staging);},"short layer staging permitted a stripe write");
    check(read_page(destination)==expected[0],"rejected transfer modified native destination");
    store::KvmemLayerViews maps;const std::array<std::uint32_t,2> model_layers{3,7};
    maps.initialize(model_layers,{0},source.stamp.view_version,192,true);
    const auto initial_digest=maps.provenance_digest();
    const auto first_view=store::restore_native_layer_stripe(archive,source,first,pool,addresses,*checkpoint,
        device,RankStreams::compute(device),staging,0,true);maps.restored(3,first_view);
    auto composite=expected[0];
    for (std::size_t p=0;p<4;++p) std::memcpy(composite.data()+host.planes[p].offset,
        expected[1].data()+host.planes[p].offset,host.planes[p].page_payload_bytes);
    check(read_page(destination)==composite && maps.layer(7).pages==std::vector<std::uint32_t>{0} &&
        maps.layer(3).pages==std::vector<std::uint32_t>{1},"first layer changed another stripe/logical map");
    const auto first_digest=maps.provenance_digest();check(first_digest!=initial_digest,"all-layer provenance omitted first target map");
    const auto second_view=store::restore_native_layer_stripe(archive,source,second,pool,addresses,*checkpoint,
        device,RankStreams::compute(device),staging,0,true);maps.restored(7,second_view);
    for (std::size_t p=4;p<8;++p) std::memcpy(composite.data()+host.planes[p].offset,
        expected[2].data()+host.planes[p].offset,host.planes[p].page_payload_bytes);
    check(read_page(destination)==composite && read_page(original[0])==expected[0] &&
        maps.layer(3).pages==std::vector<std::uint32_t>{1} && maps.layer(7).pages==std::vector<std::uint32_t>{2} &&
        maps.auxiliary_pages==std::vector<std::uint32_t>{0} && maps.validate(192)==64 &&
        maps.provenance_digest()!=first_digest,"second layer changed its peer, source checkpoint or auxiliary map");
    check(addresses.committed_frontier(*checkpoint)==0 && storage.charged_bytes()==0 && storage.disk_bytes()==disk_before,
        "layer transfer published early coverage or promoted/duplicated canonical storage");
    for (std::size_t r=0;r<3;++r) {
        std::vector<std::byte> bytes(host.page_stride);archive.records[r].read(0,bytes.data(),bytes.size());
        check(bytes==expected[r],"layer transfer mutated sealed canonical native bytes");
    }
    addresses.commit_frontier(*checkpoint,64);
    check(addresses.release_after_deactivate(*checkpoint) && addresses.release(*address) && pool.allocated_pages()==0,
        "cold layer transfer leaked native physical ownership");
    std::cout<<"cold native layer restore order="<<int(order)<<" independent maps, shared slots, K/V/scales exact, RAM=0, immutable checkpoint retained\n";
}

// Exercise contiguous native copy runs, bounded staging, multiple batches and
// a final short batch. The byte oracle includes the untouched peer layer.
void qualify_batches(DeviceContext& device,PagedKVPlaneOrder order,
    std::size_t staging_records,bool verify) {
    constexpr std::uint32_t selected_count=67,source_count=selected_count+2;
    LayoutBuilder builder;DeviceKVPagePoolSpec spec;
    spec.page_group_count=selected_count+2;spec.geometry.page_tokens=64;
    spec.geometry.device_plane_order=order;
    for (int layer=0;layer<2;++layer) {
        spec.geometry.planes.push_back({DType::I8,8,2});
        spec.geometry.planes.push_back({DType::I8,8,2});
        spec.geometry.planes.push_back({DType::FP16,1,2});
        spec.geometry.planes.push_back({DType::FP16,1,2});
    }
    const auto layout=plan_device_kv_page_pool(builder,spec);
    const auto table_layout=plan_kv_execution_tables(builder,{selected_count,1});
    DeviceArena arena(builder.finish(256));const DeviceSpan backing{arena.base(),arena.capacity()};
    DeviceKVPagePool pool(backing,layout);KVExecutionTablePool tables(backing,table_layout,pool);
    store::LogicalKVPageStore pages(pool,selected_count+2);
    store::KVAddressSpaceStore addresses(pages,tables,2,selected_count);
    const auto address=addresses.create_active(selected_count,0,device.stream);
    check(bool(address),"batch destination admission failed");
    addresses.ensure_mapped_to_tokens(*address,selected_count*64,device.stream);
    const auto host=plan_host_kv_page_layout(pool.geometry());
    kvmem::MemoryDescriptor descriptor;
    descriptor.identity={"ninfer-batch-stripe-fixture","native-v1","two-layers","state-v1"};
    descriptor.layout={"native-i8-fp16-scales",1,64,host.page_stride,256,{}};
    const std::array kinds{kvmem::PayloadPlaneKind::Key,kvmem::PayloadPlaneKind::Value,
        kvmem::PayloadPlaneKind::KeyScale,kvmem::PayloadPlaneKind::ValueScale};
    for (std::size_t p=0;p<host.planes.size();++p)
        descriptor.layout.planes.push_back({p<4?3u:7u,kinds[p%4],host.planes[p].offset,
            host.planes[p].page_payload_bytes,256,0,0,0,2});
    descriptor.capabilities={64,8192,true,true,true,true,true,true};descriptor.validate();
    kvmem::MemorySnapshot source;source.stamp={true,{21,3},7,4,source_count*64,11};
    std::vector<std::uint64_t> selected;
    for (std::uint64_t i=0;i<source_count;++i) {
        source.blocks.push_back({{{21,3},i,i*64,64,1,1},1});
        if (i>0 && i+1<source_count) selected.push_back(i);
    }
    auto spill=std::make_shared<kvmem::SpillFile>(std::filesystem::current_path(),source_count*host.page_stride);
    kvmem::HostKvStorage storage(host.page_stride,spill);
    store::NativeFrozenLayerArchive archive{descriptor,source,{}};
    std::vector<std::vector<std::byte>> expected(source_count);
    std::vector<kvmem::HostKvRecord> records;
    for (std::size_t r=0;r<source_count;++r) {
        auto& bytes=expected[r];bytes.resize(host.page_stride);
        for (std::size_t p=0;p<host.planes.size();++p)
            for (std::size_t d=0;d<host.planes[p].page_payload_bytes;++d)
                bytes[host.planes[p].offset+d]=std::byte((r*71+p*29+d*7+3)%251);
        records.push_back(storage.allocate(bytes.size(),bytes.data()));records.back().seal();
        archive.records.push_back(records.back().source());
    }
    storage.trim(0);const auto disk_before=storage.disk_bytes();
    PinnedHostBuffer io(host.page_stride);
    std::memcpy(io.data(),expected[0].data(),io.size());
    for (std::uint32_t i=0;i<selected_count;++i) {
        const std::array input{static_cast<const std::byte*>(io.data())};
        const std::array dest{addresses.physical_page(*address,i)};
        pool.copy_from_host_records(input,{},dest,host,device.stream);
    }
    device.synchronize();
    kvmem::LayerwiseMemoryCatalog catalog(descriptor,{{3,source},{7,source}});
    const kvmem::MemoryBudget budget{selected_count*64,0,source_count*64,source_count*host.page_stride};
    const auto plan=catalog.plan_layer({3,source.stamp,selected,{},budget});
    PinnedHostBuffer staging(std::max<std::size_t>(verify?host.page_stride:0,
        staging_records*plan.payload.packed_bytes()));
    const auto restored=store::restore_native_layer_stripe(archive,source,plan,pool,addresses,*address,
        device,RankStreams::compute(device),staging,0,verify);
    check(restored.blocks.size()==selected_count,"batch restore changed the selected set");
    for (std::uint32_t i=0;i<selected_count;++i) {
        const std::array src{addresses.physical_page(*address,i)};
        const std::array dst{static_cast<std::byte*>(io.data())};
        pool.copy_to_host_records(src,dst,{},host,device.stream);device.synchronize();
        auto composite=expected[0];
        for (std::size_t p=0;p<4;++p)
            std::memcpy(composite.data()+host.planes[p].offset,
                expected[selected[i]].data()+host.planes[p].offset,host.planes[p].page_payload_bytes);
        check(std::memcmp(io.data(),composite.data(),io.size())==0,
            "batch restore changed native K/V/scales, slot order or an untouched stripe");
    }
    check(addresses.committed_frontier(*address)==0 && storage.charged_bytes()==0 &&
        storage.disk_bytes()==disk_before,"batch restore published or promoted canonical history");
    check(addresses.release_after_deactivate(*address) && pool.allocated_pages()==0,"batch restore leaked a physical page");
    std::cout<<"batch native layer restore order="<<int(order)<<" staging_records="<<staging_records
        <<" verify="<<verify<<" pages="<<selected_count<<" exact\n";
}
void qualify_resident(DeviceContext& device,PagedKVPlaneOrder order,bool shared,bool partial=false) {
    constexpr std::uint32_t n=69,keep=67;
    const std::uint32_t frontier=n*64-(partial?27:0);
    LayoutBuilder builder;DeviceKVPagePoolSpec spec;
    spec.page_group_count=2*n+2;spec.geometry.page_tokens=64;spec.geometry.device_plane_order=order;
    for (int layer=0;layer<2;++layer) {
        spec.geometry.planes.push_back({DType::I8,8,2});spec.geometry.planes.push_back({DType::I8,8,2});
        spec.geometry.planes.push_back({DType::FP16,1,2});spec.geometry.planes.push_back({DType::FP16,1,2});
    }
    const auto layout=plan_device_kv_page_pool(builder,spec);
    const auto table_layout=plan_kv_execution_tables(builder,{n,2});
    DeviceArena arena(builder.finish(256));const DeviceSpan backing{arena.base(),arena.capacity()};
    DeviceKVPagePool pool(backing,layout);KVExecutionTablePool tables(backing,table_layout,pool);
    store::LogicalKVPageStore pages(pool,2*n+2);store::KVAddressSpaceStore addresses(pages,tables,3,n);
    const auto address=addresses.create_active(n,0,device.stream);check(bool(address),"resident address admission failed");
    addresses.ensure_mapped_to_tokens(*address,n*64,device.stream);
    const auto host=plan_host_kv_page_layout(pool.geometry());PinnedHostBuffer io(host.page_stride);
    std::vector<std::vector<std::byte>> expected(n,std::vector<std::byte>(host.page_stride));
    for (std::uint32_t r=0;r<n;++r) {
        for (std::size_t p=0;p<host.planes.size();++p)
            for (std::size_t d=0;d<host.planes[p].page_payload_bytes;++d)
                expected[r][host.planes[p].offset+d]=std::byte((r*71+p*29+d*7+3)%251);
        std::memcpy(io.data(),expected[r].data(),io.size());
        const std::array input{static_cast<const std::byte*>(io.data())};
        const std::array dest{addresses.physical_page(*address,r)};
        pool.copy_from_host_records(input,{},dest,host,device.stream);device.synchronize();
    }
    addresses.commit_frontier(*address,frontier);
    std::vector<DeviceKVPageHandle> originals;
    for (std::uint32_t i=0;i<n;++i) originals.push_back(addresses.physical_page(*address,i));
    const auto checkpoint=addresses.create_inactive();check(bool(checkpoint),"resident snapshot slot missing");
    if (shared) {
        auto snapshot=addresses.prepare_active_snapshot(*address,*checkpoint,frontier);
        addresses.commit_active_snapshot(std::move(snapshot),device.stream);device.synchronize();
    }
    const auto working=shared?*checkpoint:*address;
    kvmem::MemoryDescriptor descriptor;
    descriptor.identity={"resident-stripe-fixture","native-v1","two-layers","state-v1"};
    descriptor.layout={"native-i8-fp16-scales",1,64,host.page_stride,256,{}};
    const std::array kinds{kvmem::PayloadPlaneKind::Key,kvmem::PayloadPlaneKind::Value,
        kvmem::PayloadPlaneKind::KeyScale,kvmem::PayloadPlaneKind::ValueScale};
    for (std::size_t p=0;p<host.planes.size();++p)
        descriptor.layout.planes.push_back({p<4?3u:7u,kinds[p%4],host.planes[p].offset,
            host.planes[p].page_payload_bytes,256,0,0,0,2});
    descriptor.capabilities={64,8192,true,true,true,true,true,true};descriptor.validate();
    kvmem::MemorySnapshot source;source.stamp={true,{37,2},7,4,frontier,11};
    std::vector<std::uint64_t> left,right;
    for (std::uint64_t i=0;i<n;++i) {
        source.blocks.push_back({{{37,2},i,i*64,(partial && i+1==n)?37u:64u,1,1},1});source.resident.push_back(i);
        if (partial?(i!=0 && i!=2):(i>0 && i+1<n)) left.push_back(i); // overlapping gap=1 copies
        if (i!=3 && i!=39) right.push_back(i); // unchanged prefix, gap=1 then 2
    }
    const kvmem::LayerwiseMemoryCatalog catalog(descriptor,{{3,source},{7,source}});
    const kvmem::MemoryBudget budget{keep*64,0,n*64,n*host.page_stride};
    const auto a=catalog.plan_layer({3,source.stamp,left,{},budget});
    const auto b=catalog.plan_layer({7,source.stamp,right,{},budget});
    const auto ra=store::plan_native_resident_stripe(descriptor,source,a,pool);
    const auto rb=store::plan_native_resident_stripe(descriptor,source,b,pool);
    auto stale=source;++stale.stamp.history_revision;
    rejects([&]{store::plan_native_resident_stripe(descriptor,stale,a,pool);},"stale resident plan was accepted");
    auto cold=source;cold.resident.pop_back();
    rejects([&]{store::plan_native_resident_stripe(descriptor,cold,b,pool);},"cold resident plan was accepted");
    rejects([&]{store::submit_native_resident_stripe(ra,pool,addresses,working,device.stream);},
        "resident copy accepted published coverage");
    {
        store::KVLayerStripeWrite cow(addresses,working,0,n,device,device.stream);
        check(cow.copied_pages()==(shared?n-(partial?1:0):0),"resident COW admission changed shared ownership");
        cow.copy_native_pages();cow.commit_unpublished_destination();
    }
    auto unsafe=ra;unsafe.source_slots[1]=0;
    rejects([&]{store::submit_native_resident_stripe(unsafe,pool,addresses,working,device.stream);},
        "resident copy accepted an unread-source overwrite");
    cudaStream_t stream=nullptr;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CudaCompletionEvent producer(device),done(device);
    producer.record(device.stream);producer.wait(stream);
    store::submit_native_resident_stripe(ra,pool,addresses,working,stream);
    store::submit_native_resident_stripe(rb,pool,addresses,working,stream);
    done.record(stream);
    check(addresses.committed_frontier(working)==0,"resident submission published early");
    done.synchronize();CUDA_CHECK(cudaStreamDestroy(stream));
    const auto compare=[&](DeviceKVPageHandle page,const std::vector<std::byte>& reference) {
        const std::array src{page};const std::array dst{static_cast<std::byte*>(io.data())};
        pool.copy_to_host_records(src,dst,{},host,device.stream);device.synchronize();
        check(std::memcmp(io.data(),reference.data(),io.size())==0,"resident GPU compaction changed native bytes");
    };
    for (std::uint32_t i=0;i<keep;++i) {
        auto composite=expected[left[i]];
        for (std::size_t p=4;p<8;++p)
            std::memcpy(composite.data()+host.planes[p].offset,
                expected[right[i]].data()+host.planes[p].offset,host.planes[p].page_payload_bytes);
        compare(addresses.physical_page(working,i),composite);
    }
    // A second Pressure starts from different per-layer logical maps in the
    // same physical pages. Resolving IDs through a common first-layer map would
    // pass the first compaction and corrupt this one.
    auto current_a=source,current_b=source;
    current_a.resident=left;current_a.stamp=a.plan.next.stamp;
    current_b.resident=right;current_b.stamp=b.plan.next.stamp;
    auto left2=left,right2=right;left2.erase(left2.begin()+4);left2.erase(left2.begin());
    right2.erase(right2.begin()+6);right2.erase(right2.begin()+5);
    const kvmem::LayerwiseMemoryCatalog next_catalog(descriptor,{{3,current_a},{7,current_b}});
    const auto next_a=next_catalog.plan_layer({3,current_a.stamp,left2,{},budget});
    const auto next_b=next_catalog.plan_layer({7,current_b.stamp,right2,{},budget});
    const auto recipe_a=store::plan_native_resident_stripe(descriptor,current_a,next_a,pool);
    const auto recipe_b=store::plan_native_resident_stripe(descriptor,current_b,next_b,pool);
    addresses.commit_frontier(working,keep*64-(partial?27:0));
    {
        store::KVLayerStripeWrite cow(addresses,working,0,n,device,device.stream);
        cow.copy_native_pages();cow.commit_unpublished_destination();
    }
    store::submit_native_resident_stripe(recipe_a,pool,addresses,working,device.stream);
    store::submit_native_resident_stripe(recipe_b,pool,addresses,working,device.stream);
    device.synchronize();
    for (std::size_t i=0;i<left2.size();++i) {
        auto composite=expected[left2[i]];
        for (std::size_t p=4;p<8;++p)
            std::memcpy(composite.data()+host.planes[p].offset,
                expected[right2[i]].data()+host.planes[p].offset,host.planes[p].page_payload_bytes);
        compare(addresses.physical_page(working,static_cast<std::uint32_t>(i)),composite);
    }
    if (shared) for (std::uint32_t i=0;i<n;++i) compare(originals[i],expected[i]);
    // Releasing an unpublished destination after the private fence is the
    // cancellation path; never manufacture committed coverage for cleanup.
    check(addresses.release_after_deactivate(working),"resident cancelled address leaked");
    check(addresses.release(shared?*address:*checkpoint) && pool.allocated_pages()==0,"resident compaction leaked COW pages");
    std::cout<<"resident GPU stripe order="<<int(order)<<" shared="<<shared<<" partial="<<partial
        <<" overlap, independent maps, K/V/scales exact, fenced cancellation, immutable checkpoint retained\n";
}

// Different sentinel data in the archive and resident pool expose spurious reads.
// The last plane represents a peer layer sharing the same physical page table.
void qualify_bounded_reload(DeviceContext& device, PagedKVPlaneOrder order) {
    constexpr std::size_t count = 5;
    LayoutBuilder builder;
    DeviceKVPagePoolSpec spec;
    spec.page_group_count = count;
    spec.geometry.page_tokens = 64;
    spec.geometry.device_plane_order = order;
    for (const auto& plane : std::vector<KVPlaneGeometry>{
             {DType::I8, 16, 2}, {DType::I8, 16, 2}, {DType::FP16, 1, 2},
             {DType::FP16, 1, 2}, {DType::I32, 1, 1}, {DType::I8, 16, 2}})
        spec.geometry.planes.push_back(plane);
    const auto layout = plan_device_kv_page_pool(builder, spec);
    const auto table_layout = plan_kv_execution_tables(builder, {count, 1});
    DeviceArena arena(builder.finish(256));
    const DeviceSpan backing{arena.base(), arena.capacity()};
    DeviceKVPagePool pool(backing, layout);
    KVExecutionTablePool tables(backing, table_layout, pool);
    store::LogicalKVPageStore pages(pool, count);
    store::KVAddressSpaceStore addresses(pages, tables, 2, count);
    auto address = addresses.create_active(count, 0, device.stream);
    check(bool(address), "bounded reload address admission failed");
    addresses.ensure_mapped_to_tokens(*address, count * 64, device.stream);
    const auto host = plan_host_kv_page_layout(pool.geometry());
    PinnedHostBuffer initial(count * host.page_stride), actual(count * host.page_stride), stage(host.page_stride);
    auto* bytes = static_cast<std::byte*>(initial.data());
    for (std::size_t i = 0; i < initial.size(); ++i) bytes[i] = std::byte((i + i / 251) % 251);
    std::array<DeviceKVPageHandle, count> handles;
    for (std::size_t i = 0; i < count; ++i) handles[i] = addresses.physical_page(*address, i);
    pool.copy_from_host(bytes, host, handles, device.stream);
    const std::array<std::uint32_t, count> old{5, 10, 20, 30, 40}, chosen{4, 5, 20, 40, 44},
                                           counters{0, 0, 1, 0, 1};
    const auto plan = store::plan_compact_page_moves(old, chosen, counters, 1);
    const std::array<std::size_t, 5> planes{0, 1, 2, 3, 4};
    const std::array<std::size_t, 3> keys{0, 2, 4};
    std::array<unsigned, count> reads{};
    const auto archive_byte = [](std::size_t dst, std::size_t offset) {
        return std::byte((dst * 37 + offset * 11) % 241);
    };
    store::transfer_compact_pages(plan, planes, keys, pool, addresses, *address, device.stream, &stage,
        [&](std::uint32_t dst, std::size_t off, void* output, std::size_t len) {
            ++reads.at(dst);
            for (std::size_t j = 0; j < len; ++j)
                static_cast<std::byte*>(output)[j] = archive_byte(dst, off+j);
        });
    check(reads == std::array<unsigned, count>{5, 0, 0, 3, 5}, "wrong set of archive reads");
    pool.copy_to_host(handles, static_cast<std::byte*>(actual.data()), host, device.stream);
    device.synchronize();
    for (std::size_t dst = 0; dst < count; ++dst) {
        for (std::size_t p = 0; p < host.planes.size(); ++p) {
            const auto& plane = host.planes[p];
            const bool peer = p == 5;
            const bool canonical = !peer && (dst == 0 || dst == 4 || (dst == 3 && (p == 0 || p == 2 || p == 4)));
            for (std::size_t j = 0; j < plane.page_payload_bytes; ++j) {
                const auto off = plane.offset + j;
                const auto expected = canonical ? archive_byte(dst, off)
                    : bytes[(peer ? dst : static_cast<std::size_t>(plan.sources[dst])) * host.page_stride + off];
                check(static_cast<const std::byte*>(actual.data())[dst * host.page_stride + off] == expected,
                      "bounded reload changed a resident V, peer layer, or canonical key plane");
            }
        }
    }
    check(addresses.release_after_deactivate(*address) && pool.allocated_pages() == 0,
          "bounded reload leaked native ownership");
}

void qualify_native_moves() {
    const std::vector<std::uint32_t> old{1,3,5,7,9,11}, keep{0,1,3,7,11,12};
    const std::vector<std::uint32_t> counters{0,2,1,2};
    const auto m=store::plan_compact_page_moves(old,keep,counters,2);
    check(m.sources==std::vector<std::int32_t>{-1,0,1,3,5,-1},"wrong resident source");
    check(m.cold==std::vector<std::uint32_t>{0,5} && m.capped==std::vector<std::uint32_t>{2},
          "wrong cold or forced reload pages");
    check(m.counts==std::vector<std::uint32_t>{0,1,0,2,1,0},"unmoved blocks consumed a move");
    const auto zero=store::plan_compact_page_moves(old,keep,{},0);
    check(zero.capped==std::vector<std::uint32_t>{1,2,4},"limit zero reused a moved page");
    const auto again=store::plan_compact_page_moves(keep,keep,m.counts,2);
    check(again.first_changed==keep.size() && again.counts==m.counts,"identity move changed reuse history");
}

}
int main() {
    try {
        qualify_native_moves();
        int count=0;const auto status=cudaGetDeviceCount(&count);
        if (ninfer::test::cuda_unavailable(status) || (status==cudaSuccess && !count)) return 77;
        CUDA_CHECK(status);DeviceContext device(0);
        for (auto order:{PagedKVPlaneOrder::PageMajor,PagedKVPlaneOrder::HeadMajor}) {
            qualify_bounded_reload(device,order);
            qualify_resident(device,order,false);
            qualify_resident(device,order,true);
            qualify_resident(device,order,false,true);
            qualify(device,order);
            qualify_batches(device,order,1,false);
            qualify_batches(device,order,2,false);
            qualify_batches(device,order,80,false);
            qualify_batches(device,order,2,true);
            qualify_batches(device,order,80,true);
        }
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
