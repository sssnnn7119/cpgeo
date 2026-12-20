#include <cpgeo.hpp>

#include <iostream>

/// Evaluate one UV point on an octahedral control surface.
/// @return Zero after printing the physical coordinates.
int main()
{
    using namespace cpgeo::api;
    const double vertices[] = {1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
    const Index triangles[] = {4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 5, 1, 0, 5, 2, 1, 5, 3, 2, 5, 0, 3};
    CPGEO surface({vertices, triangles}, {3});

    const double uv[] = {0.2, 0.4};
    const auto point = surface.evaluate_uv(uv);
    for (const double coordinate : point.m_positions)
    {
        std::cout << coordinate << ' ';
    }
    std::cout << '\n';
}
