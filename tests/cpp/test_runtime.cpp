#include "check.h"
#include "runtime.h"

#include <cpgeo.h>
#include <thread>

/// Checks shared C and C++ settings across threads and resolution of the automatic budget.
///
/// @return Zero when the configuration and budget checks pass.
int main()
{
    CHECK(cpgeo::get_max_threads() == 0);
    CHECK(cpgeo::thread_budget() > 0);
    CHECK(cpgeo_set_max_threads(1) == CPGEO_OK);
    const auto entry_budget = cpgeo::thread_budget();
    std::thread worker([] {
        CHECK(cpgeo::get_max_threads() == 1);
        cpgeo::set_max_threads(4);
    });
    worker.join();
    std::size_t configured = 0;
    CHECK(cpgeo_get_max_threads(&configured) == CPGEO_OK && configured == 4);
    CHECK(entry_budget == 1 && cpgeo::thread_budget() == 4);
    cpgeo::set_max_threads(0);
    CHECK(cpgeo::thread_budget() > 0);
}
