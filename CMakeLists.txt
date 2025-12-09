cmake_minimum_required(VERSION 3.10)
project(quadratic_fit_fits)

set(CMAKE_C_STANDARD 99)

find_package(PkgConfig REQUIRED)
pkg_check_modules(CFITSIO REQUIRED cfitsio)
pkg_check_modules(OPENBLAS REQUIRED openblas)
pkg_check_modules(LAPACKE REQUIRED lapacke)

include_directories(${CFITSIO_INCLUDE_DIRS} ${OPENBLAS_INCLUDE_DIRS} ${LAPACKE_INCLUDE_DIRS})
link_directories(${CFITSIO_LIBRARY_DIRS} ${OPENBLAS_LIBRARY_DIRS} ${LAPACKE_LIBRARY_DIRS})

add_executable(quadratic_fit src/main.c)
target_link_libraries(quadratic_fit ${CFITSIO_LIBRARIES} ${OPENBLAS_LIBRARIES} ${LAPACKE_LIBRARIES} m)
