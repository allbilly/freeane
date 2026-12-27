cmake_minimum_required(VERSION 3.24)
project(FreeANEPhone LANGUAGES C CXX OBJCXX)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND PROBE_DIR)
    set(host_probe ON)
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS" OR NOT EXISTS "${LLAMA}/ggml/src/ggml-freeane")
    message(FATAL_ERROR "Use the iOS build script and freeane-fea/ios")
endif()
if(PROBE_DIR)
    add_library(phone_coreml STATIC probe/runtime.mm ../src/matmul.cpp)
    set_target_properties(phone_coreml PROPERTIES OBJCXX_STANDARD 17 XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES)
    target_include_directories(phone_coreml PUBLIC ../include PRIVATE ../src)
    add_library(freeane::freeane ALIAS phone_coreml)
else()
    find_package(freeane CONFIG REQUIRED)
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_FREEANE ON CACHE BOOL "" FORCE)
foreach(flag GGML_OPENMP GGML_NATIVE GGML_METAL GGML_BLAS GGML_ACCELERATE
             LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS
             LLAMA_BUILD_SERVER LLAMA_CURL)
    set(${flag} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory("${LLAMA}" llama EXCLUDE_FROM_ALL)
add_executable(FreeANEPhone MACOSX_BUNDLE main.mm)
if(PROBE_DIR)
    set(projection "${PROBE_DIR}/dynamic-32-576-576.mlmodelc")
    if(NOT EXISTS "${projection}/model.espresso.net" OR NOT EXISTS "${PROBE_DIR}/conv-192-576.head")
        message(FATAL_ERROR "Run ios/probe/check.py and use its output directory")
    endif()
    target_sources(FreeANEPhone PRIVATE probe/baseline.mm)
    target_compile_definitions(FreeANEPhone PRIVATE FREEANE_COREML_PROBE=1)
    target_compile_definitions(ggml-freeane PRIVATE FREEANE_COREML_PROBE=1)
    target_link_libraries(FreeANEPhone PRIVATE "-framework CoreML")
    if(host_probe)
        target_compile_options(phone_coreml PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
        target_compile_options(FreeANEPhone PRIVATE -fobjc-arc)
        target_link_libraries(FreeANEPhone PRIVATE llama ggml freeane::freeane "-framework Foundation")
        set_target_properties(FreeANEPhone PROPERTIES OBJCXX_STANDARD 17 MACOSX_BUNDLE OFF)
        file(GLOB framing "${PROBE_DIR}/conv-*.head" "${PROBE_DIR}/conv-*.tail")
        file(COPY ${framing} DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
        return()
    endif()
    add_custom_command(TARGET FreeANEPhone POST_BUILD
        COMMAND ${CMAKE_COMMAND} "-Dprojection=${projection}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/probe/bundle.cmake" VERBATIM)
endif()
target_compile_options(FreeANEPhone PRIVATE -fobjc-arc -fobjc-arc-exceptions)
target_link_libraries(FreeANEPhone PRIVATE llama ggml freeane::freeane "-framework UIKit")
set_target_properties(FreeANEPhone PROPERTIES OBJCXX_STANDARD 17
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
    XCODE_GENERATE_SCHEME YES XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY 1
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${BUNDLE_ID}"
    XCODE_ATTRIBUTE_GENERATE_INFOPLIST_FILE YES
    XCODE_ATTRIBUTE_INFOPLIST_KEY_UILaunchScreen_Generation YES
    XCODE_ATTRIBUTE_INFOPLIST_KEY_LSSupportsOpeningDocumentsInPlace YES
    XCODE_ATTRIBUTE_CURRENT_PROJECT_VERSION 1 XCODE_ATTRIBUTE_MARKETING_VERSION 0.1)
