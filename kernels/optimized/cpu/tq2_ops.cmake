if(NOT DEFINED EXECUTORCH_ROOT)
    get_filename_component(EXECUTORCH_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
endif()

set(TQ2_SRC_DIR "${EXECUTORCH_ROOT}/kernels/optimized/cpu")

add_library(tq2_cpu_ops STATIC
    ${TQ2_SRC_DIR}/op_linear_tq2_0.cpp
    ${TQ2_SRC_DIR}/op_linear_tq2_0_register.cpp
)

if(DEFINED CMAKE_INSTALL_PREFIX AND EXISTS "${CMAKE_INSTALL_PREFIX}/include")
    set(_tq2_installed_include "${CMAKE_INSTALL_PREFIX}/include")
else()
    set(_tq2_installed_include "")
endif()

target_include_directories(tq2_cpu_ops PUBLIC
    ${EXECUTORCH_ROOT}
    ${EXECUTORCH_ROOT}/..
    $<$<BOOL:${_tq2_installed_include}>:${_tq2_installed_include}>
    $<$<BOOL:${_tq2_installed_include}>:${_tq2_installed_include}/executorch/runtime/core/portable_type/c10>
)

if(TARGET executorch_core)
    target_link_libraries(tq2_cpu_ops PUBLIC executorch_core)
elseif(TARGET executorch)
    target_link_libraries(tq2_cpu_ops PUBLIC executorch)
endif()

install(TARGETS tq2_cpu_ops
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES
    ${TQ2_SRC_DIR}/op_linear_tq2_0.h
    DESTINATION include/executorch/kernels/optimized/cpu
)
