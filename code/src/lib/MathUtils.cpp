#include <MathUtils.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace dnn {

double dotProduct(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) {
    throw std::invalid_argument("Vectors are of different lengths");
  }
  double res = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    res += a[i] * b[i];
  }
  return res;
}

double sum(const std::vector<double> &value) {
  double res = 0.0;
  for (const double &v : value) {
    res += v;
  }
  return res;
}

// was here
std::vector<double> encodeAsOneHot(double value, std::size_t numClasses) {
  if (value < 0.0 || value >= static_cast<double>(numClasses)) {
    throw std::out_of_range("encodeAsOneHot: value " + std::to_string(value) +
                            " is out of range for " +
                            std::to_string(numClasses) + " classes");
  }

  std::vector<double> encoded(numClasses, 0.0);
  encoded[static_cast<std::size_t>(value)] = 1.0;
  return encoded;
}

template <class T> std::vector<double> normalize(const std::vector<T> &values) {
  auto n = std::vector<T>(values);

  auto &max = values[0];
  for (const auto &v : values) {
    if (v > max) {
      max = v;
    }
  }

  for (auto &v : n) {
    v /= max;
  }

  return n;
}

template <class T>
std::vector<double> normalize(const std::vector<T> &values, int maxValue) {
  auto n = std::vector<T>(values);
  for (auto &v : n) {
    v /= maxValue;
  }

  return n;
}
} // namespace dnn
