#include "models/qwen3_5/program/storage/kvmem_snapshot.h"
#include "models/qwen3_5/program/storage/kvmem_payload_budget.h"
#include "runtime/engine/storage_failure.h"
#include "kvmem/spill_io.hpp"
#include <array>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <future>
#include <atomic>
using namespace kvmem;
using namespace ninfer::models::qwen3_5;
static void require(bool ok) { if (!ok) throw std::runtime_error("snapshot invariant failed"); }
struct OpenGateOnExit {
    std::promise<void>& promise;
    ~OpenGateOnExit() { try { promise.set_value(); } catch(const std::future_error&) {} }
};

void prepared_payload_budget_counts_real_owners() {
    using ninfer::models::qwen3_5::detail::KvmemPayloadBudget;
    constexpr size_t stride=16;
    HostKvStorage storage(128);
    std::vector<HostKvRecord> archive;
    for(size_t i=0;i<2;++i) { archive.push_back(storage.allocate(stride));archive.back().seal(); }
    auto checkpoint=capture_kvmem_snapshot(archive,2,true,storage);
    auto prepared=fork_kvmem_snapshot(*checkpoint);
    // An old-tail reader outlives eviction of the archive that created it.
    const auto old_tail=archive[1].storage_identity();
    auto reader=archive[1].source();
    archive.clear();
    require(storage.charged_bytes()==3*stride);
    KvmemPayloadBudget before;
    before.reserve(4*stride); // Complete request archive, including future growth.
    for(const auto& record:prepared) before.cover(record.storage_identity());
    checkpoint->account([&](const void* id,size_t bytes){before.require(id,bytes);});
    before.require(old_tail,stride);before.require(old_tail,stride);
    require(before.used()==5*stride && before.fits(5*stride) && !before.fits(5*stride-1));

    // Writing a shared partial tail creates a distinct version. The sealed CP
    // and an in-flight old-tail reader each cost one additional record, even
    // though the source's cache directory is already gone.
    const uint8_t replacement=51;
    prepared.back().write(0,&replacement,1);prepared.back().seal();
    require(storage.charged_bytes()==4*stride);
    KvmemPayloadBudget after;
    after.reserve(4*stride);
    for(const auto& record:prepared) after.cover(record.storage_identity());
    checkpoint->account([&](const void* id,size_t bytes){after.require(id,bytes);});
    after.require(old_tail,stride);
    require(after.used()==6*stride && !after.fits(5*stride));
    reader={};require(storage.charged_bytes()==3*stride);
    KvmemPayloadBudget drained;
    drained.reserve(4*stride);
    for(const auto& record:prepared) drained.cover(record.storage_identity());
    checkpoint->account([&](const void* id,size_t bytes){drained.require(id,bytes);});
    require(drained.used()==5*stride && drained.fits(5*stride));
    checkpoint.reset();prepared.clear();require(storage.charged_bytes()==0);

    KvmemPayloadBudget overflow;
    const auto maximum=std::numeric_limits<uint64_t>::max();
    overflow.reserve(maximum-7);
    bool rejected=false;
    try { overflow.reserve(8); } catch(const std::overflow_error&) { rejected=true; }
    require(rejected && overflow.used()==maximum-7);
    int allocation_identity=0;
    rejected=false;
    try { overflow.require(&allocation_identity,8); } catch(const std::overflow_error&) { rejected=true; }
    require(rejected && overflow.used()==maximum-7);
    // A rejected addition cannot poison de-duplication for the same identity.
    overflow.require(&allocation_identity,7);
    require(overflow.used()==maximum && overflow.fits(maximum));
    overflow.require(&allocation_identity,7);
    require(overflow.used()==maximum);
}

void phase_credit_covers_real_captures() {
    using namespace ninfer::models::qwen3_5::detail;
    constexpr size_t stride=16, page_tokens=64;
    for (const size_t frontier : {size_t(1),size_t(8),size_t(63),size_t(64),size_t(65)}) {
        HostKvStorage storage(12*stride);
        std::vector<HostKvRecord> archive;
        const auto pages=(frontier+page_tokens-1)/page_tokens;
        for (size_t i=0;i<pages;++i) { archive.push_back(storage.allocate(stride));archive.back().seal(); }
        const auto primary=storage.charged_bytes();
        auto query=capture_kvmem_snapshot(archive,pages,frontier%page_tokens!=0,storage);
        const auto private_bytes=storage.charged_bytes()-primary;
        require(private_bytes==(frontier%page_tokens ? stride : 0));

        // Real partial-tail capture consumes future-growth slack, not another
        // whole-page charge above an already larger complete-history quote.
        const auto envelope=kvmem_payload_envelope(8*stride,primary,private_bytes);
        require(envelope==8*stride);
        KvmemPayloadBudget budget;
        budget.reserve(envelope);
        uint64_t credit=envelope;
        for (const auto& record:archive) budget.require(record.storage_identity(),record.size(),credit);
        query->account([&](const void* id,size_t bytes){budget.require(id,bytes,credit);});
        require(budget.used()==envelope && credit==envelope-storage.charged_bytes());
        auto alias=query;
        const auto after_capture=credit;
        alias->account([&](const void* id,size_t bytes){budget.require(id,bytes,credit);});
        require(credit==after_capture && budget.used()==envelope);

        // At a short output frontier the temporary real allocation is instead
        // the phase peak. It cannot disappear behind a smaller history quote.
        const auto short_envelope=kvmem_payload_envelope(primary,primary,private_bytes);
        require(short_envelope==storage.charged_bytes());
        KvmemPayloadBudget short_budget;
        short_budget.reserve(short_envelope);
        uint64_t short_credit=short_envelope;
        for (const auto& record:archive) short_budget.require(record.storage_identity(),record.size(),short_credit);
        query->account([&](const void* id,size_t bytes){short_budget.require(id,bytes,short_credit);});
        require(short_credit==0 && short_budget.used()==storage.charged_bytes());
        alias.reset();query.reset();archive.clear();require(storage.charged_bytes()==0);
    }

    // Multiple optional versions can exhaust the same future-growth envelope.
    // Distinct real tail identities above that envelope remain fully charged.
    HostKvStorage storage(8*stride);
    std::vector<HostKvRecord> archive;
    archive.push_back(storage.allocate(stride));archive.back().seal();
    KvmemPayloadBudget budget;budget.reserve(4*stride);
    budget.cover(archive.front().storage_identity());
    uint64_t credit=3*stride;
    std::vector<std::shared_ptr<const KvSnapshot>> captures;
    for (size_t count=1;count<=4;++count) {
        captures.push_back(capture_kvmem_snapshot(archive,1,true,storage));
        captures.back()->account([&](const void* id,size_t bytes){budget.require(id,bytes,credit);});
        require(storage.charged_bytes()==(count+1)*stride);
        require(budget.used()==(count<=3 ? 4 : 5)*stride);
        require(budget.fits(4*stride)==(count<=3));
    }
    require(credit==0);
    // A foreign reader is a real surviving owner after this request releases
    // its reservations and every checkpoint directory. It gets no old credit.
    auto work=captures.back()->blocks().front()->record();
    const auto work_id=work.storage_identity();
    captures.clear();archive.clear();require(storage.charged_bytes()==stride);
    KvmemPayloadBudget cancelled;
    cancelled.require(work_id,work.size());cancelled.require(work_id,work.size());
    require(cancelled.used()==storage.charged_bytes());
    work={};require(storage.charged_bytes()==0);

    const auto maximum=std::numeric_limits<uint64_t>::max();
    bool rejected=false;
    try { (void)kvmem_payload_envelope(maximum,maximum,1); }
    catch(const std::overflow_error&) { rejected=true; }
    require(rejected); // max(history, ...) cannot conceal an overflowing phase.
    KvmemPayloadBudget overflow;overflow.reserve(maximum-3);
    uint64_t allowance=2;int identity=0;
    rejected=false;
    try { overflow.require(&identity,6,allowance); }
    catch(const std::overflow_error&) { rejected=true; }
    require(rejected && overflow.used()==maximum-3 && allowance==2);
    overflow.require(&identity,5,allowance);
    require(overflow.used()==maximum && allowance==0);
    allowance=2;overflow.require(&identity,5,allowance);
    require(allowance==2); // A duplicate cannot spend a second owner's credit.
    rejected=false;
    try { overflow.reserve(3,allowance); }
    catch(const std::overflow_error&) { rejected=true; }
    require(rejected && overflow.used()==maximum && allowance==2);
    overflow.reserve(2,allowance);require(overflow.used()==maximum && allowance==0);
}

void only_storage_budget_becomes_request_overload() {
    using ninfer::runtime::request_storage_failure;
    HostKvStorage storage(16);
    std::array<uint8_t,16> expected{};expected.fill(71);
    auto peer=storage.allocate(expected.size(),expected.data());peer.seal();
    std::exception_ptr exhausted;
    try { (void)storage.allocate(1); }
    catch(const MemoryError& error) {
        require(error.code()==MemoryErrorCode::BudgetExceeded);
        exhausted=std::current_exception();
    }
    require(bool(exhausted));
    std::string original;
    try { std::rethrow_exception(exhausted); }
    catch(const MemoryError& error) { original=error.what(); }
    bool overloaded=false;
    try { std::rethrow_exception(request_storage_failure(exhausted)); }
    catch(const ninfer::RequestError& error) {
        overloaded=error.kind()==ninfer::RequestErrorKind::Overloaded && original==error.what();
    }
    require(overloaded && storage.charged_bytes()==16);
    require(std::equal(expected.begin(),expected.end(),peer.data()));
    require(!request_storage_failure({}));
    for(const auto code : {MemoryErrorCode::InvalidPlan,MemoryErrorCode::Unsupported,
            MemoryErrorCode::Stale,MemoryErrorCode::Pending,MemoryErrorCode::TransferFailed,
            MemoryErrorCode::Disconnected,MemoryErrorCode::InvalidSession}) {
        const auto error=std::make_exception_ptr(MemoryError(code,"preserve storage failure"));
        require(request_storage_failure(error)==error);
        try { std::rethrow_exception(request_storage_failure(error)); }
        catch(const MemoryError& value) { require(value.code()==code); }
    }
    const auto invariant=std::make_exception_ptr(std::logic_error("checkpoint invariant"));
    const auto nonstandard=std::make_exception_ptr(17);
    const auto already_classified=std::make_exception_ptr(ninfer::RequestError(
        ninfer::RequestErrorKind::Unavailable,"worker unavailable"));
    require(request_storage_failure(invariant)==invariant);
    require(request_storage_failure(nonstandard)==nonstandard);
    require(request_storage_failure(already_classified)==already_classified);
}

// Exercise the same native capture/fork helpers used by history preparation.
// A selected prefix must not keep the unrelated suffix alive through its parent
// directory owner, including when the selected frontier is a partial KV page.
void evict_long_source_after_fork() {
    constexpr size_t stride=16, history_pages=320, page_tokens=64;
    for (const size_t frontier : {size_t(1),size_t(8),size_t(63),size_t(64),size_t(65),size_t(4097),size_t(18000)}) {
        HostKvStorage storage((history_pages+3)*stride);
        const auto prefix_pages=(frontier+page_tokens-1)/page_tokens;
        std::vector<HostKvRecord> directory_archive;
        const auto append=[&](size_t page) {
            std::array<uint8_t,stride> value{};
            for(size_t i=0;i<stride;++i) value[i]=uint8_t(page*11+i);
            directory_archive.push_back(storage.allocate(stride,value.data()));
            directory_archive.back().seal();
        };
        for(size_t page=0;page<prefix_pages;++page) append(page);
        auto selected=capture_kvmem_snapshot(directory_archive,prefix_pages,frontier%page_tokens!=0,storage);
        const auto expected=selected->read();
        for(size_t page=prefix_pages;page<history_pages;++page) append(page);
        auto endpoint=capture_kvmem_snapshot(directory_archive,history_pages,false,storage);
        auto first=fork_kvmem_snapshot(*selected), second=fork_kvmem_snapshot(*selected);
        const auto before=storage.charged_bytes();
        require(before>=history_pages*stride);

        // Evict the parent entry, not the immutable data held by each request.
        directory_archive.clear();endpoint.reset();
        require(storage.charged_bytes()==prefix_pages*stride);
        require(before-storage.charged_bytes()>=(history_pages-prefix_pages)*stride);
        require(selected->read()==expected);
        for(size_t page=0;page<prefix_pages;++page) {
            std::array<uint8_t,stride> got{};
            second[page].read(0,got.data(),stride);
            require(std::equal(got.begin(),got.end(),expected.begin()+page*stride));
        }
        // Reusing the directory's containers must not redirect either branch.
        append(999);
        auto replacement=capture_kvmem_snapshot(directory_archive,1,false,storage);
        require(replacement->read()!=std::vector<uint8_t>(expected.begin(),expected.begin()+stride));
        require(selected->read()==expected);
        directory_archive.clear();replacement.reset();

        const uint8_t changed=uint8_t(expected.back()^0xff);
        first.back().write(stride-1,&changed,1);first.back().seal();
        require(storage.charged_bytes()==(prefix_pages+1)*stride);
        require(selected->read()==expected);
        first.clear(); // Cancelling one request preserves the other and its CP.
        require(storage.charged_bytes()==prefix_pages*stride);
        selected.reset();
        require(storage.charged_bytes()==prefix_pages*stride);
        second.clear();require(storage.charged_bytes()==0);
    }
}

void evicted_source_running_read_keeps_exact_charge() {
    constexpr size_t stride=16, history_pages=48;
    auto disk=std::make_shared<SpillFile>(std::filesystem::temp_directory_path(),history_pages*stride);
    HostKvStorage storage(stride,disk);
    std::array<uint8_t,stride> expected{};expected.fill(43);
    std::vector<HostKvRecord> directory_archive;
    directory_archive.push_back(storage.allocate(stride,expected.data()));directory_archive.back().seal();
    auto selected=capture_kvmem_snapshot(directory_archive,1,false,storage);
    for(size_t i=1;i<history_pages;++i) {
        directory_archive.push_back(storage.allocate(stride));directory_archive.back().seal();
    }
    auto branch=fork_kvmem_snapshot(*selected);
    const auto read_identity=branch[0].storage_identity();
    auto read_source=branch[0].source();
    storage.trim(0);
    require(storage.charged_bytes()==0 && disk->charged_bytes()==history_pages*stride);
    std::promise<void> started,release;
    auto gate=release.get_future().share();
    std::array<uint8_t,stride> actual{};
    StorageIoQueue queue(2,2*stride,1);
    OpenGateOnExit release_on_error{release};
    auto running=queue.submit(stride,[source=read_source,&started,gate,&actual] {
        auto lease=source.lease();started.set_value();gate.wait();
        lease.read(0,actual.data(),actual.size());
    });
    started.get_future().wait();
    // The pending copy also owns its source, but cancellation releases it.
    std::atomic<bool> queued_published{false};
    auto queued=queue.submit(stride,[source=read_source,&queued_published] { queued_published=true; });
    require(queued.cancel());
    require(!running.cancel()); // Started work must drain; it is not freed early.
    directory_archive.clear();selected.reset();branch.clear();read_source={};
    require(storage.charged_bytes()==0 && disk->charged_bytes()==stride);
    require(queue.pinned_bytes()==stride);
    ninfer::models::qwen3_5::detail::KvmemPayloadBudget cancelled;
    cancelled.require(read_identity,stride);
    require(cancelled.used()==disk->charged_bytes());
    release.set_value();running.wait();
    try { queued.wait(); } catch(const MemoryError&) {}
    require(actual==expected && !queued_published);
    require(storage.charged_bytes()==0 && disk->charged_bytes()==0 && queue.pinned_bytes()==0);
}

int main() {
    prepared_payload_budget_counts_real_owners();
    phase_credit_covers_real_captures();
    only_storage_budget_becomes_request_overload();
    evict_long_source_after_fork();
    evicted_source_running_read_keeps_exact_charge();
    HostKvStorage storage(4096);
    {
        std::array<uint8_t,16> bytes{}; bytes.fill(7);
        std::vector<HostKvRecord> archive;
        for (int i=0;i<3;++i) { archive.push_back(storage.allocate(16,bytes.data())); archive.back().seal(); }
        auto a=capture_kvmem_snapshot(archive,3,true,storage);
        require(kvmem_snapshot_covers(a,3,16));
        require(!kvmem_snapshot_covers(a,2,24) && !kvmem_snapshot_covers(a,4,16));
        require(!kvmem_snapshot_covers({},3,16) && !kvmem_snapshot_covers(a,SIZE_MAX,16));
        auto old=a->read();
        auto b=capture_kvmem_snapshot(archive,3,true,storage,a);
        require(a->blocks()[0]==b->blocks()[0] && a->blocks()[1]==b->blocks()[1]);
        require(a->blocks()[2]!=b->blocks()[2]);
        require(storage.charged_bytes()==80);
        uint8_t changed=99; archive[2].write(3,&changed,1); archive[2].seal();
        auto c=capture_kvmem_snapshot(archive,3,true,storage,b);
        require(a->read()==old && b->read()==old && c->read()!=old);
        require(storage.charged_bytes()==96);
        // Same logical page index after replay is a new allocation/version.
        archive[0]=storage.allocate(16,bytes.data()); archive[0].seal();
        auto replay=capture_kvmem_snapshot(archive,3,true,storage,c);
        require(replay->blocks()[0]!=c->blocks()[0]);
        // Independent branches can mutate while their retained source is read.
        auto left=fork_kvmem_snapshot(*a), right=fork_kvmem_snapshot(*a);
        std::thread l([&]{uint8_t v=31;left[0].write(0,&v,1);});
        std::thread r([&]{uint8_t v=32;right[0].write(0,&v,1);});
        l.join();r.join();require(a->read()==old);
        require(left[0].data()[0]==31 && right[0].data()[0]==32);
    }
    require(storage.charged_bytes()==0);
    {
        HostKvStorage tight(16); std::array<uint8_t,16> bytes{};
        std::vector<HostKvRecord> records; records.push_back(tight.allocate(16,bytes.data()));records[0].seal();
        bool capture_failed=false;
        try { capture_kvmem_snapshot(records,1,true,tight); }
        catch(const MemoryError& e){capture_failed=e.code()==MemoryErrorCode::BudgetExceeded;}
        require(capture_failed && tight.charged_bytes()==16);
        auto snapshot=capture_kvmem_snapshot(records,1,false,tight);
        uint8_t v=1;bool failed=false;
        try {records[0].write(0,&v,1);} catch(const MemoryError& e){failed=e.code()==MemoryErrorCode::BudgetExceeded;}
        require(failed && snapshot->read()==std::vector<uint8_t>(16) && tight.charged_bytes()==16);
    }
    {
        auto disk=std::make_shared<SpillFile>(std::filesystem::temp_directory_path(),4096);
        HostKvStorage cold(32,disk);std::array<uint8_t,16> bytes{};bytes.fill(23);
        std::vector<HostKvRecord> records;
        for(int i=0;i<2;++i){records.push_back(cold.allocate(16,bytes.data()));records.back().seal();}
        auto snapshot=capture_kvmem_snapshot(records,2,false,cold);
        auto expected=snapshot->read();records.clear();cold.trim(0);
        require(cold.charged_bytes()==0 && disk->charged_bytes()==32);
        auto owners=fork_kvmem_snapshot(*snapshot);
        require(snapshot->read()==expected && cold.charged_bytes()==0);
        require(disk->stats().read_bytes>=32 && disk->stats().written_bytes==32);
        owners.clear();snapshot.reset();require(disk->charged_bytes()==0);
    }
    {
        // Cancellation cannot publish queued work or release a running lease.
        HostKvStorage held(16);std::array<uint8_t,16> bytes{};
        std::vector<HostKvRecord> records;records.push_back(held.allocate(16,bytes.data()));records[0].seal();
        auto snapshot=capture_kvmem_snapshot(records,1,false,held);records.clear();
        StorageIoQueue queue(2,32,1);std::promise<void> started,release;
        auto gate=release.get_future().share();std::atomic<bool> published{false};
        auto running=queue.submit(16,[snapshot,&started,gate]{started.set_value();gate.wait();require(snapshot->read().size()==16);});
        started.get_future().wait();
        auto queued=queue.submit(16,[snapshot,&published]{published=true;});
        require(queued.cancel());snapshot.reset();
        require(held.charged_bytes()==16);
        release.set_value();running.wait();try{queued.wait();}catch(const std::exception&){}
        require(!published && held.charged_bytes()==0 && queue.pinned_bytes()==0);
    }
    std::cout << "NInfer snapshot host invariants passed (RAM, SSD, cancellation)\n";
  return 0;
}
