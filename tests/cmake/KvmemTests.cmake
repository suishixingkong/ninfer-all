# KVMem / layerwise-memory qualification that the kvmem patch chain registered in a
# monolithic tests/CMakeLists.txt. The modular include split dropped these entries;
# restore them here so the scenario surface stays built and runnable.
#
# Sources live under tests/models/qwen3_5 (program-level contracts) and
# tests/experimental (engine-level scenario probes).

# --- checkpoint / query policy -------------------------------------------------
ninfer_add_test(ninfer_kvmem_checkpoint_recompute_test
  SOURCES models/qwen3_5/test_checkpoint_recompute_policy.cpp)
target_compile_features(ninfer_kvmem_checkpoint_recompute_test PRIVATE cxx_std_20)

ninfer_add_test(ninfer_kvmem_checkpoint_pool_test
  SOURCES models/qwen3_5/test_checkpoint_buffer_pool.cpp LIBRARIES ninfer_core ninfer_model_runtime)

# --- memory statistics / accounting --------------------------------------------
ninfer_add_test(ninfer_memory_statistics_layout
  SOURCES models/qwen3_5/test_memory_statistics_layout.cpp LIBRARIES ninfer_core kvmem)

ninfer_add_test(ninfer_memory_statistics_budget_test
  SOURCES models/qwen3_5/test_memory_statistics_budget.cpp LIBRARIES ninfer_core kvmem)

# --- layerwise ownership / payload / staging ----------------------------------
ninfer_add_test(ninfer_layerwise_multiowner_test
  SOURCES models/qwen3_5/test_layerwise_multiowner.cpp LIBRARIES kvmem ninfer::json)

ninfer_add_test(ninfer_layerwise_checkpoint_payload_test
  SOURCES models/qwen3_5/test_layerwise_checkpoint_payload.cpp LIBRARIES kvmem)

ninfer_add_test(ninfer_layerwise_staging_test
  SOURCES models/qwen3_5/test_layerwise_staging.cpp LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_layerwise_output_physical_test
  SOURCES models/qwen3_5/test_layerwise_output_physical.cpp LIBRARIES ninfer_model_runtime)

# test_layerwise_query_output_keys.cpp needs the isolated test-flag attention object
# (test_set_normalized_key_observer); that TU is not in this tree, so the source stays
# unregistered until the hook is rebuilt.

ninfer_add_test(ninfer_layerwise_graph_feedback_plan
  SOURCES experimental/layerwise_graph_feedback_plan.cpp LIBRARIES ninfer_model_runtime kvmem)

# --- host capacity / physical native / snapshot -------------------------------
ninfer_add_test(ninfer_kvmem_host_capacity_test
  SOURCES models/qwen3_5/test_kvmem_host_capacity.cpp)
target_compile_features(ninfer_kvmem_host_capacity_test PRIVATE cxx_std_20)

# Opt-in real model otherwise; --cpu keeps the host-only contract runnable here.
ninfer_add_test(ninfer_layerwise_physical_native_test
  SOURCES models/qwen3_5/test_layerwise_physical_native.cpp LIBRARIES ninfer_engine ninfer::json
  TEST_ARGS --cpu)
target_compile_features(ninfer_layerwise_physical_native_test PRIVATE cxx_std_20)

# Backend manifest/storage invariants; deliberately no model or CUDA dependency.
ninfer_add_test(ninfer_kvmem_snapshot_test
  SOURCES test_kvmem_snapshot.cpp
    ${NINFER_KVMEM_SOURCE_DIR}/src/host/host_kv_storage.cpp
    ${NINFER_KVMEM_SOURCE_DIR}/src/host/spill_io.cpp
  LIBRARIES Threads::Threads)
target_include_directories(ninfer_kvmem_snapshot_test PRIVATE ${NINFER_KVMEM_SOURCE_DIR}/include)
target_compile_features(ninfer_kvmem_snapshot_test PRIVATE cxx_std_17)

# --- engine-level scenario probes (long prompt / recall / window / spill) ------
# Each takes an artifact, a draft count and a KV type on its command line (`ninfer_tests <name>`
# prints the usage), so none of them is a test: registered bare they would run the usage path and
# report a failure that says nothing about the engine. They are built for a hand run.
foreach(probe memory_sessions memory_ram_budget memory_concurrency memory_vision
               memory_disk memory_ngram active_kv_ssd ssd_failure migration_concurrency)
  ninfer_add_test(ninfer_${probe} MANUAL
    SOURCES experimental/${probe}.cpp LIBRARIES ninfer::engine)
endforeach()
# ssd_failure additionally links the spill contract.
target_link_libraries(ninfer_ssd_failure PRIVATE kvmem)

# The p4 drivers take an artifact, a KV type and an output path on their command line as well.
ninfer_add_test(ninfer_p4_retrieval MANUAL
  SOURCES experimental/p4_retrieval.cpp LIBRARIES ninfer::engine)
ninfer_add_test(ninfer_p4_history MANUAL
  SOURCES experimental/p4_history.cpp LIBRARIES ninfer::engine)
ninfer_add_test(ninfer_memory_formats MANUAL
  SOURCES experimental/p4_history.cpp LIBRARIES ninfer::engine)
ninfer_add_test(ninfer_p4_quality MANUAL
  SOURCES experimental/p4_quality.cpp LIBRARIES ninfer::engine)
