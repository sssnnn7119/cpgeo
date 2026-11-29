#pragma once

namespace cpgeo::detail
{
  /// Limits nested kernel calls on this worker to a single execution thread.
  class SerialRegion
  {
  public:
    SerialRegion() noexcept;
    ~SerialRegion();
    SerialRegion(const SerialRegion &) = delete;
    SerialRegion &operator=(const SerialRegion &) = delete;
    /// Reports whether the current thread is executing a parallel scheduler task.
    static bool active() noexcept;
  };
} // namespace cpgeo::detail
