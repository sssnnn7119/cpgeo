#include "check.h"
#include "runtime.h"

#include <stdexcept>
#include <thread>

/// Checks shared kernel settings across threads and resolution of the automatic budget.
///
/// @return Zero when the configuration and budget checks pass.
int main()
{
    CHECK(cpgeo::get_max_threads() == 0);
    CHECK(cpgeo::thread_budget() > 0);
    cpgeo::set_max_threads(1);
    const auto entry_budget = cpgeo::thread_budget();
    std::thread worker([] {
        CHECK(cpgeo::get_max_threads() == 1);
        cpgeo::set_max_threads(4);
    });
    worker.join();
    CHECK(cpgeo::get_max_threads() == 4);
    CHECK(entry_budget == 1 && cpgeo::thread_budget() == 4);
    cpgeo::run_serially([] {
        CHECK(cpgeo::thread_budget() == 1);
        try
        {
            cpgeo::run_serially([] { throw std::runtime_error("nested task"); });
            CHECK(false);
        }
        catch (const std::runtime_error &)
        {
            CHECK(cpgeo::thread_budget() == 1);
        }
        std::thread independent([] { CHECK(cpgeo::thread_budget() == 4); });
        independent.join();
    });
    CHECK(cpgeo::thread_budget() == 4);
    cpgeo::set_max_threads(0);
    CHECK(cpgeo::thread_budget() > 0);
}
