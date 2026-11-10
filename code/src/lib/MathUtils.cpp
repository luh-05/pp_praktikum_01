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

} // namespace dnn
