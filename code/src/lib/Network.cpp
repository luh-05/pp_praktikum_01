#include "Layer.h"
#include "activation/ActivationFunction.h"
#include "loss/LossFunction.h"
#include <Network.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace dnn {

// 6a

Network::Network(
    std::vector<std::tuple<std::vector<std::vector<double>>,
                           std::vector<double>, ActivationFunction *>>
        layerParameters,
    LossFunction *lossFunction) {
  this->ownedLossFunction = lossFunction;
  for (size_t i = 0; i < layerParameters.size(); ++i) {
    addLayer(std::get<0>(layerParameters.at(i)).size(),
             std::get<0>(layerParameters.at(i)).at(0).size(),
             std::get<2>(layerParameters.at(i)));
    this->layers.at(i)->setParameters(std::get<0>(layerParameters.at(i)),
                                      std::get<1>(layerParameters.at(i)));
  }
}

Network::~Network() {
  for (auto *l : this->layers) {
    delete l;
  }
  delete this->ownedLossFunction; // vllt nicht
}

// 6b

Network &Network::addLayer(uint64_t inputDim, uint64_t outputDim,
                           ActivationFunction *activationFunction) {
  uint64_t layerID = this->layers.size();
  this->layers.push_back(
      new Layer(layerID, nextSeed, inputDim, outputDim, activationFunction));
  this->nextSeed += 1;
  return *this;
}

const std::vector<double> &Network::getLayerInput(uint64_t layerId) const {
  if (layerId <= 0) {
    return initialInput;
  }
  return layers.at(layerId - 1)->getActivationOutput();
}

// 6c

void Network::fullForwardPropagation(const std::vector<double> &input) {
  std::vector<double> nextInput = input;
  for (auto &layer : this->layers) {
    layer->forwardPropagation(nextInput);
    nextInput = layer->getActivationOutput();
  }
  this->output = nextInput;
}

void Network::fullBackwardPropagation(
    const std::vector<double> &predictedOutput,
    const std::vector<double> &actualOutput) {
  std::vector<double> dACurr =
      this->ownedLossFunction->getGradient(predictedOutput, actualOutput);
  for (size_t i = this->layers.size() - 1; i >= 0; --i) {
    if (i == 0) {
      this->layers.at(i)->backwardPropagation(dACurr, this->initialInput);
    }
    this->layers.at(i)->backwardPropagation(
        dACurr, this->layers.at(i - 1)->getActivationOutput());
    dACurr = this->layers.at(i)->getDPreviousLayerOutput();
  }
}

// was here

void Network::setLossFunction(LossFunction *lossFunction) {
  delete this->ownedLossFunction;
  this->ownedLossFunction = lossFunction;
}

const LossFunction *Network::getLossFunction() const {
  return ownedLossFunction;
}

const std::vector<double> &Network::getOutput() const { return output; }

const std::vector<double> &Network::getCostHistory() const {
  return costHistory;
}

const std::vector<double> &Network::getAccuracyHistory() const {
  return accuracyHistory;
}

const std::vector<Layer *> &Network::getLayers() const { return layers; }

void Network::setLayers(std::vector<Layer *> newLayers) {
  for (Layer *layer : layers) {
    delete layer;
  }
  layers = std::move(newLayers);
  initialInput.clear();
  output.clear();
  costHistory.clear();
  accuracyHistory.clear();
}

} // namespace dnn
