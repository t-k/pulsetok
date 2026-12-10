cmake_minimum_required(VERSION 3.21)
project(pulsetok VERSION 0.4.1 LANGUAGES C)

if(MSVC)
  add_compile_options(/utf-8 /volatile:iso)
endif()

option(PULSETOK_BUILD_SHARED "Build shared library in addition to static library" ON)
option(PULSETOK_BUILD_CLI "Build ptok_cli command-line tool" ON)
option(PULSETOK_BUILD_TESTS "Build C11 unit and integration test suite" OFF)

set(PULSETOK_SOURCES
  native/generated/PtokWire.c
  native/src/ptok_utf8_ucat.c
  native/src/ptok_pretok.c
  native/src/ptok_unorm.c
  native/src/ptok_vocab.c
  native/src/ptok_unigram.c
  native/src/ptok_hf_json.c
  native/src/ptok_bpe.c
)

set(PULSETOK_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/native/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/native/runtime"
  "${CMAKE_CURRENT_SOURCE_DIR}/native/generated"
  "${CMAKE_CURRENT_SOURCE_DIR}/native/src"
)

# On Windows (MSVC/clang-cl), a shared library `pulsetok.dll` also emits an import
# library `pulsetok.lib`; give the static archive a distinct basename on WIN32 so
# static and shared targets never collide in multi-target builds or `cmake --install`.
if(WIN32)
  set(PULSETOK_STATIC_OUTPUT_NAME pulsetok_static)
else()
  set(PULSETOK_STATIC_OUTPUT_NAME pulsetok)
endif()

add_library(pulsetok_static STATIC ${PULSETOK_SOURCES})
set_target_properties(pulsetok_static PROPERTIES
  OUTPUT_NAME ${PULSETOK_STATIC_OUTPUT_NAME}
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(pulsetok_static
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${PULSETOK_INCLUDE_DIRS}
)

if(NOT WIN32)
  find_package(Threads REQUIRED)
  target_link_libraries(pulsetok_static PUBLIC Threads::Threads)
endif()

add_library(pulsetok::pulsetok ALIAS pulsetok_static)

if(PULSETOK_BUILD_SHARED)
  add_library(pulsetok_shared SHARED ${PULSETOK_SOURCES})
  set_target_properties(pulsetok_shared PROPERTIES
    OUTPUT_NAME pulsetok
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    WINDOWS_EXPORT_ALL_SYMBOLS ON
  )
  target_include_directories(pulsetok_shared
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native/include>
      $<INSTALL_INTERFACE:include>
    PRIVATE
      ${PULSETOK_INCLUDE_DIRS}
  )
  if(NOT WIN32)
    target_link_libraries(pulsetok_shared PUBLIC Threads::Threads)
  endif()
endif()

if(PULSETOK_BUILD_CLI)
  add_executable(ptok_cli tools/ptok_cli.c)
  set_target_properties(ptok_cli PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  # The bt-check command reads the encoder's internal tables.
  target_include_directories(ptok_cli PRIVATE ${PULSETOK_INCLUDE_DIRS})
  target_compile_definitions(ptok_cli PRIVATE PTOK_CLI_BT_CHECK)
  target_link_libraries(ptok_cli PRIVATE pulsetok_static)
endif()

if(PULSETOK_BUILD_TESTS)
  enable_testing()
  add_executable(pulsetok_test_main test/test_main.c)
  set_target_properties(pulsetok_test_main PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_include_directories(pulsetok_test_main PRIVATE ${PULSETOK_INCLUDE_DIRS})
  target_link_libraries(pulsetok_test_main PRIVATE pulsetok_static)
  add_test(NAME pulsetok_c11_tests COMMAND pulsetok_test_main)
endif()

include(GNUInstallDirs)
install(FILES native/include/pulsetok.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS pulsetok_static
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
if(PULSETOK_BUILD_SHARED)
  install(TARGETS pulsetok_shared
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
endif()
if(PULSETOK_BUILD_CLI)
  install(TARGETS ptok_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
