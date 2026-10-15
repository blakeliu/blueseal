#pragma once

#if defined(_WIN32) || defined(__CYGWIN__)
    #if defined(BLUESEAL_BUILDING_DLL)
        #define BLUESEAL_API __declspec(dllexport)
    #else
        #define BLUESEAL_API __declspec(dllimport)
    #endif
    #define BLUESEAL_LOCAL
#else
    #if defined(__GNUC__) && __GNUC__ >= 4
        #define BLUESEAL_API __attribute__((visibility("default")))
        #define BLUESEAL_LOCAL __attribute__((visibility("hidden")))
    #else
        #define BLUESEAL_API
        #define BLUESEAL_LOCAL
    #endif
#endif
