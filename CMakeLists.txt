cmake_minimum_required(VERSION 3.16)
project(showdownAITest C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(BUILD_LEGACY_NATIVE_SHOWDOWN "Build the old native C Showdown websocket client" OFF)
option(ENABLE_OPENMP "Enable OpenMP CPU parallelization" ON)

if(BUILD_LEGACY_NATIVE_SHOWDOWN)
    find_package(LibWebSockets REQUIRED)
    find_package(CURL REQUIRED)
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        message(STATUS "OpenMP enabled for CPU training kernels")
    else()
        message(STATUS "OpenMP requested but unavailable; building single-threaded")
    endif()
else()
    message(STATUS "OpenMP disabled")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(SHOWDOWN_CLIENT_SOURCES
	src/main.c
	src/neural_net.c
	src/game_state.c
	src/observation.c
	src/episode.c
	src/gru_model.c
	src/id_tables.c
	src/state_value.c
	src/request_parser.c
	src/action_mapper.c
	src/raw_battle_state.c
	src/event_parser.c
	src/inference_engine.c
	src/observation_builder.c
	src/runtime_protocol.c
	src/replay_io.c
	src/env_session.c
	src/checkpoint.c
	src/gru_trainer.c
	src/action_value.c
	src/action_semantics.c
	src/tactical_scoring.c
	src/tactical_policy.c
	src/policy_decoding.c
	src/tactical_audit.c
	src/target_sidecar.c
	src/artifact_io.c
	src/action_optimizer_state.c
	src/action_record_learner.c
	src/action_record_learner_cli.c
	src/target_behavior.c
	src/target_records.c
	src/target_audit.c
	src/target_context_fit.c
	src/target_labels.c
	src/target_context.c
	src/counterfactual_data.c
	src/policy_evaluation.c
	src/learning_diagnostics.c
	src/validation_split.c
)

if(BUILD_LEGACY_NATIVE_SHOWDOWN)
    list(APPEND SHOWDOWN_CLIENT_SOURCES src/showdown_client.c)
endif()

add_executable(showdown_client ${SHOWDOWN_CLIENT_SOURCES})

# lower optimization for the large command dispatcher
# normal optimization elsewhere
set_source_files_properties(src/main.c PROPERTIES
    COMPILE_OPTIONS "$<$<AND:$<CONFIG:Release>,$<C_COMPILER_ID:GNU>>:-O2>"
)

set(SHOWDOWN_LEGALITY_TEST_SOURCES
	src/legality_tests.c
	src/request_parser.c
	src/action_mapper.c
	src/id_tables.c
)

add_executable(showdown_legality_tests ${SHOWDOWN_LEGALITY_TEST_SOURCES})

add_executable(showdown_tactical_tests
    src/tactical_scoring_tests.c
    src/tactical_scoring.c
    src/tactical_policy.c
    src/policy_decoding.c
    src/tactical_audit.c
    src/target_labels.c
    src/target_context.c
    src/action_mapper.c
    src/request_parser.c
    src/action_semantics.c
    src/id_tables.c
)

set(SHOWDOWN_RECONSTRUCTION_TEST_SOURCES
	src/reconstruction_tests.c
	src/action_optimizer_state_tests.c
	src/action_record_learner_tests.c
	src/neural_net.c
	src/observation.c
	src/episode.c
	src/gru_model.c
	src/gru_trainer.c
	src/action_value.c
	src/action_semantics.c
	src/tactical_scoring.c
	src/tactical_policy.c
	src/policy_decoding.c
	src/tactical_audit.c
	src/target_sidecar.c
	src/artifact_io.c
	src/action_optimizer_state.c
	src/action_record_learner.c
	src/action_record_learner_cli.c
	src/target_behavior.c
	src/target_records.c
	src/target_audit.c
	src/target_context_fit.c
	src/target_labels.c
	src/target_context.c
	src/counterfactual_data.c
	src/policy_evaluation.c
	src/learning_diagnostics.c
	src/validation_split.c
	src/id_tables.c
	src/state_value.c
	src/request_parser.c
	src/action_mapper.c
	src/raw_battle_state.c
	src/event_parser.c
	src/inference_engine.c
	src/observation_builder.c
	src/runtime_protocol.c
	src/replay_io.c
	src/env_session.c
	src/checkpoint.c
)

add_executable(showdown_reconstruction_tests ${SHOWDOWN_RECONSTRUCTION_TEST_SOURCES})

if(ENABLE_OPENMP AND OpenMP_C_FOUND)
    target_link_libraries(showdown_client PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(showdown_legality_tests PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(showdown_reconstruction_tests PRIVATE OpenMP::OpenMP_C)
endif()

if(BUILD_LEGACY_NATIVE_SHOWDOWN)
    target_compile_definitions(showdown_client PRIVATE HAVE_NATIVE_SHOWDOWN_CLIENT=1)
    target_link_libraries(showdown_client PRIVATE websockets)
    target_link_libraries(showdown_client PRIVATE CURL::libcurl)
endif()

# unix math library
if(UNIX)
    target_link_libraries(showdown_client PRIVATE m)
    target_link_libraries(showdown_legality_tests PRIVATE m)
    target_link_libraries(showdown_tactical_tests PRIVATE m)
    target_link_libraries(showdown_reconstruction_tests PRIVATE m)
endif()

add_library(entity_trial_core STATIC
    src/state_value.c
    src/entity_encoder.c
    src/trial_policy.c
    src/candidates.c
    src/battle_features.c
    src/tactical_scoring.c
    src/trial_model.c
    src/trial_store.c
    src/teacher_replay.c
    src/observation.c
    src/observation_builder.c
    src/action_mapper.c
    src/request_parser.c
    src/raw_battle_state.c
    src/event_parser.c
    src/inference_engine.c
    src/runtime_protocol.c
    src/target_context.c
    src/id_tables.c
    src/artifact_io.c
)
target_compile_definitions(entity_trial_core PUBLIC ENTITY_TRIAL_VOCAB)
if(UNIX)
    target_link_libraries(entity_trial_core PUBLIC m)
endif()
add_executable(entity_trial src/trial_cli.c)
target_link_libraries(entity_trial PRIVATE entity_trial_core)
add_executable(entity_trial_tests src/trial_tests.c)
target_link_libraries(entity_trial_tests PRIVATE entity_trial_core)
add_executable(entity_distill src/entity_distill.c)
target_link_libraries(entity_distill PRIVATE entity_trial_core)

add_executable(entity_imitation src/entity_imitation.c)
target_link_libraries(entity_imitation PRIVATE entity_trial_core)
