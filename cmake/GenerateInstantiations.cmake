macro(detail_generate_instantiation_files)
    cmake_path(GET header FILENAME header_file)
    set(ROL_EXPLICIT_INSTANTIATION_CPP_INCLUDE "${header_file}")
    set(ROL_EXPLICIT_INSTANTIATION_NAMESPACE "${namespace_name}")
    list(JOIN instantiation_definitions ";\n" ROL_EXPLICIT_INSTANTIATION_DEFINITIONS)
    string(APPEND ROL_EXPLICIT_INSTANTIATION_DEFINITIONS ";")
    list(TRANSFORM instantiation_definitions PREPEND "extern ")
    list(JOIN instantiation_definitions ";\n" ROL_EXPLICIT_INSTANTIATION_DECLARATIONS)
    string(APPEND ROL_EXPLICIT_INSTANTIATION_DECLARATIONS ";")
    set(ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_INCLUDED "ROL_${instantiation_id}_EXPLICIT_INSTANTIATION_INCLUDED")
    cmake_path(GET header STEM header_stem)
    set(ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_HPP "${header_stem}_instantiation_decl.hpp")
    set(ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_CPP "${header_stem}_instantiation_def.cpp")

    set(INSTANTIATIONS_DIR instantiations)

    if(EXISTS "${CMAKE_BINARY_DIR}/${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_HPP}")
        write_file(
            "${CMAKE_BINARY_DIR}/${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_CPP}"
            "${ROL_EXPLICIT_INSTANTIATION_DEFINITIONS}"
            APPEND
        )
        write_file(
            "${CMAKE_BINARY_DIR}/${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_HPP}"
            "${ROL_EXPLICIT_INSTANTIATION_DECLARATIONS}"
            APPEND
        )
    else()
        configure_file(
            "${PROJECT_SOURCE_DIR}/cmake/ROL_explicit_instantiation.hpp.in"
            "${CMAKE_BINARY_DIR}/${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_HPP}"
        )
        configure_file(
            "${PROJECT_SOURCE_DIR}/cmake/ROL_explicit_instantiation.cpp.in"
            "${CMAKE_BINARY_DIR}/${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_CPP}"
        )
        list(APPEND explicit_instantiation_cpp_list_local "${INSTANTIATIONS_DIR}/${ROL_EXPLICIT_INSTANTIATION_CLASS_EXTERN_CPP}")
    endif()
endmacro()

macro(detail_affirm_header_exists)
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/${header}")
        message(FATAL_ERROR "Header specified for explicit instantiation ${header} does not exist.")
        message(FATAL_ERROR "Header specified for explicit instantiation ${header} does not exist.")
    endif()
endmacro()

macro(detail_generate_instantiation_id)
    string(REGEX REPLACE "[^A-Za-z0-9]+" "_" instantiation_id "${header}")
    string(TOUPPER "${instantiation_id}" instantiation_id)
endmacro()

# 
# Generates explicit instantiations found in instantiations.json files
#  explicit_instantiation_cpp_list: On return, contains a list of cpp files that must be compiled.
function(generate_instantiations explicit_instantiation_cpp_list)

file(REMOVE_RECURSE ${CMAKE_BINARY_DIR}/instantiations/)

file(GLOB_RECURSE instantiation_manifests
    LIST_DIRECTORIES false
    CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/instantiations.json"
)

foreach(manifest_path IN LISTS instantiation_manifests)
    message(STATUS "Found instantiation manifest: ${manifest_path}")

    # Reconfigure when an existing manifest's contents change.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest_path}")

    file(READ "${manifest_path}" manifest_json)

    # Parse and generate instantiation files here.
    string(JSON class_count ERROR_VARIABLE classes_error LENGTH "${manifest_json}" classes)

    if(classes_error STREQUAL "NOTFOUND" AND class_count GREATER 0)
        math(EXPR class_last_index "${class_count} - 1")

        foreach(class_index RANGE 0 ${class_last_index})
            string(JSON header GET "${manifest_json}" classes ${class_index} header)
            string(JSON template_name GET "${manifest_json}" classes ${class_index} template)
            string(JSON argument_count LENGTH "${manifest_json}" classes ${class_index} arguments)

            detail_generate_instantiation_id()
            detail_affirm_header_exists()

            if(argument_count EQUAL 0)
                message(WARNING "No class instantiations provided for header ${header}")
                continue()
            endif()

            message(STATUS "Instantiating ${template_name}: ${argument_count} specialization(s)")

            math(EXPR argument_last_index "${argument_count} - 1")
            set(instantiation_definitions "")
            foreach(argument_index RANGE 0 ${argument_last_index})
                string(JSON template_arguments GET
                    "${manifest_json}"
                    classes ${class_index}
                    arguments ${argument_index}
                )
                set(specialization "${template_name}<${template_arguments}>")
                list(APPEND instantiation_definitions "template class ${specialization}")
            endforeach()
            detail_generate_instantiation_files()
       endforeach()
    endif()

    string(JSON function_count ERROR_VARIABLE functions_error LENGTH "${manifest_json}" functions)

    if(functions_error STREQUAL "NOTFOUND" AND function_count GREATER 0)
        math(EXPR function_last_index "${function_count} - 1")

        foreach(function_index RANGE 0 ${function_last_index})
            string(JSON header GET "${manifest_json}" functions ${function_index} header)
            string(JSON instantiation_count LENGTH "${manifest_json}" functions ${function_index} instantiations)

            detail_generate_instantiation_id()
            detail_affirm_header_exists()

            if(instantiation_count EQUAL 0)
                message(WARNING "No function instantiations provided for header ${header}")
                continue()
            endif()

            math(EXPR instantiation_last_index "${instantiation_count} - 1")

            set(instantiation_definitions "")
            foreach(instantiation_index RANGE 0 ${instantiation_last_index})
                string(JSON instantiation GET
                    "${manifest_json}"
                    functions ${function_index}
                    instantiations ${instantiation_index}
                )
                list(APPEND instantiation_definitions "template ${instantiation}")
                message(STATUS "Instantiating ${instantiation}")
            endforeach()
            detail_generate_instantiation_files()
        endforeach()
    endif()

endforeach()

set(${explicit_instantiation_cpp_list} ${explicit_instantiation_cpp_list_local} PARENT_SCOPE)

endfunction()