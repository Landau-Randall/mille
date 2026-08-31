cmake_minimum_required(VERSION 3.16)

project(mille
    VERSION 0.1.0
    DESCRIPTION "Small C inference engine"
    LANGUAGES C
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MILLE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

add_library(mille STATIC
    src/math/bfloat16.c
)

add_library(mille::mille ALIAS mille)

target_include_directories(mille
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(mille PUBLIC c_std_11)

if(MSVC)
    target_compile_options(mille PRIVATE /W4)
    if(MILLE_WARNINGS_AS_ERRORS)
        target_compile_options(mille PRIVATE /WX)
    endif()
else()
    target_compile_options(mille PRIVATE -Wall -Wextra -Wpedantic)
    if(MILLE_WARNINGS_AS_ERRORS)
        target_compile_options(mille PRIVATE -Werror)
    endif()
endif()

include(CTest)

if(BUILD_TESTING)
    add_executable(test_bfloat16
        tests/test_bfloat16.c
    )

    target_link_libraries(test_bfloat16 PRIVATE mille::mille)

    if(MSVC)
        target_compile_options(test_bfloat16 PRIVATE /W4)
        if(MILLE_WARNINGS_AS_ERRORS)
            target_compile_options(test_bfloat16 PRIVATE /WX)
        endif()
    else()
        target_compile_options(test_bfloat16 PRIVATE -Wall -Wextra -Wpedantic)
        if(MILLE_WARNINGS_AS_ERRORS)
            target_compile_options(test_bfloat16 PRIVATE -Werror)
        endif()
    endif()

    add_test(NAME bfloat16 COMMAND test_bfloat16)
endif()
