# WebAssembly build of the scorer with a one-page demo.
#
# Use ../build-wasm-simd.sh. Needs the Emscripten SDK (4.0.23 is the version
# sherpa-onnx's WebAssembly builds are tested with) and, in assets/, the files
# listed in assets/README.md.

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "PRONUNCIADA_ENABLE_WASM needs the Emscripten toolchain file; use ../build-wasm-simd.sh")
endif()

# The page fetches the model and the language files itself (they are cached
# by the browser and loaded per language), so nothing is packed into the
# module.

set(exported_functions
  PronunciadaWasmCreate
  PronunciadaWasmCreateFromBuffers
  PronunciadaWasmDestroy
  PronunciadaWasmLanguage
  PronunciadaWasmScore
  PronunciadaWasmCreateExternal
  PronunciadaWasmDestroyExternal
  PronunciadaWasmExternalLanguage
  PronunciadaWasmExternalError
  PronunciadaWasmPrepare
  PronunciadaWasmRunFeatures
  PronunciadaWasmRunFrames
  PronunciadaWasmOutputNames
  PronunciadaWasmSetOutput
  PronunciadaWasmFinish
)
set(mangled_exported_functions)
foreach(x IN LISTS exported_functions)
  list(APPEND mangled_exported_functions "_${x}")
endforeach()
list(JOIN mangled_exported_functions "," all_exported_functions)

# Memory the page reserves at start; it grows when more is needed (one
# language needs about 300 MB while a recording is scored).
set(PRONUNCIADA_WASM_INITIAL_MEMORY "128MB" CACHE STRING "Initial WebAssembly memory")

add_executable(pronunciada-wasm-main pronunciada-wasm-main.cc)
target_link_libraries(pronunciada-wasm-main pronunciada-c-api)

# C++ exceptions. Emscripten compiles `catch` out unless it is asked not to,
# and a throw then aborts the whole module: the library's own error handling
# (a malformed target, a bundle that does not match) needs this flag on our
# code at compile time and on the module at link time. The prebuilt ONNX
# Runtime library was built without it: it has throws and no catch of either
# kind, so it links with both, and an error thrown inside it now reaches our
# catch instead of aborting.
#   -fwasm-exceptions  WebAssembly's own exceptions: no cost while nothing is
#                      thrown; every browser that runs the SIMD build has them
#   -fexceptions       through JavaScript: works everywhere, slower calls
#   (empty)            off, as before
set(PRONUNCIADA_WASM_EXCEPTIONS "-fwasm-exceptions" CACHE STRING
  "Exception support of the WebAssembly build: -fwasm-exceptions, -fexceptions or empty")
if(PRONUNCIADA_WASM_EXCEPTIONS)
  foreach(t IN ITEMS pronunciada-core pronunciada-c-api pronunciada-wasm-main)
    target_compile_options(${t} PRIVATE ${PRONUNCIADA_WASM_EXCEPTIONS})
  endforeach()
  target_link_options(pronunciada-wasm-main PRIVATE ${PRONUNCIADA_WASM_EXCEPTIONS})
endif()
# linker settings as separate arguments, so that a path with a space works
target_link_options(pronunciada-wasm-main PRIVATE
  -sFORCE_FILESYSTEM=1
  -sINITIAL_MEMORY=${PRONUNCIADA_WASM_INITIAL_MEMORY}
  -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=2GB
  -sSTACK_SIZE=10485760
  "-sEXPORTED_FUNCTIONS=[_malloc,_free,${all_exported_functions}]"
  "-sEXPORTED_RUNTIME_METHODS=['ccall','stringToUTF8','lengthBytesUTF8','UTF8ToString','HEAPF32','HEAPU8','FS']"
)

# The same module as an ES module with a factory function, for the npm package
# (cpp/npm): `import createPronunciadaModule from "./pronunciada-module.mjs"`.
add_executable(pronunciada-module pronunciada-wasm-main.cc)
target_link_libraries(pronunciada-module pronunciada-c-api)
set_target_properties(pronunciada-module PROPERTIES SUFFIX ".mjs")
if(PRONUNCIADA_WASM_EXCEPTIONS)
  target_compile_options(pronunciada-module PRIVATE ${PRONUNCIADA_WASM_EXCEPTIONS})
  target_link_options(pronunciada-module PRIVATE ${PRONUNCIADA_WASM_EXCEPTIONS})
endif()
target_link_options(pronunciada-module PRIVATE
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sEXPORT_NAME=createPronunciadaModule
  -sENVIRONMENT=web,worker,node
  -sINITIAL_MEMORY=${PRONUNCIADA_WASM_INITIAL_MEMORY}
  -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=2GB
  -sSTACK_SIZE=10485760
  "-sEXPORTED_FUNCTIONS=[_malloc,_free,${all_exported_functions}]"
  "-sEXPORTED_RUNTIME_METHODS=['stringToUTF8','lengthBytesUTF8','UTF8ToString','HEAPF32','HEAPU8']"
)

install(
  FILES
    "$<TARGET_FILE_DIR:pronunciada-module>/pronunciada-module.mjs"
    "$<TARGET_FILE_DIR:pronunciada-module>/pronunciada-module.wasm"
  DESTINATION
    bin/npm
)

install(
  FILES
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.js"
    "$<TARGET_FILE_DIR:pronunciada-wasm-main>/pronunciada-wasm-main.wasm"
    "index.html"
    "demo.css"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../site/samples/en-learner-1.mp3"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../site/samples/en-learner-1.json"
    "app.js"
    "pronunciada.js"
    "text-engine.mjs"
    "text-worker.js"
    "logo-light.svg"
    "selftest.html"
    "selftest.js"
    "_headers"
  DESTINATION
    bin/wasm
)
