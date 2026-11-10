#pragma once

#include <vector>
namespace dnn {

double dotProduct(const std::vector<double> &a, const std::vector<double> &b);

double sum(const std::vector<double> &values);

// Encodes value as a one-hot vector of numClasses elements: the element at
// index value is 1.0 and every other element is 0.0. Throws std::out_of_range
// if value is negative or >= numClasses.
std::vector<double> encodeAsOneHot(double value, std::size_t numClasses);

template <class T> std::vector<double> normalize(const std::vector<T> &values) {
  auto n = std::vector<double>();

  for (const auto &v : values) {
    n.push_back(v);
  }

  auto *max = &values.at(0);
  for (const auto &v : values) {
    if (v > *max) {
      max = &v;
    }
  }

  for (auto &v : n) {
    v /= *max;
  }

  return n;
}

template <class T>
std::vector<double> normalize(const std::vector<T> &values, int maxValue) {
  auto n = std::vector<double>();

  for (const auto &v : values) {
    n.push_back(v);
  }

  for (auto &v : n) {
    v /= maxValue;
  }

  return n;
}
} // namespace dnn
