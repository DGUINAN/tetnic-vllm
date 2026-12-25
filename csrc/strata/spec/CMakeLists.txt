# Speculation: suffix/prompt-lookup drafter, draft-length controller, draft policy and source.
# Adapted from Strata's strata_spec block (MIT); see TETNIC.md. The MTP head and verify windows are engine-level and come with expert_store/prefill.
set(_s ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_library(strata_spec STATIC ${_s}/suffix_drafter.cpp ${_s}/controller.cpp ${_s}/draft_policy.cpp ${_s}/draft_source.cpp)
target_include_directories(strata_spec PUBLIC ${STRATA_ROOT}/include)
target_link_libraries(strata_spec PUBLIC strata_warnings)
if(STRATA_BUILD_TESTS)
  foreach(_t suffix_drafter_test controller_test draft_policy_test)
    add_executable(${_t} ${_s}/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE strata_spec)
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
endif()
