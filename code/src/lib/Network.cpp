#include "Layer.h"
#include "activation/ActivationFunction.h"
#include "loss/LossFunction.h"
#include <Network.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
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
    addLayer(std::get<0>(layerParameters.at(i)).at(0).size(),
             std::get<0>(layerParameters.at(i)).size(),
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
  this->layers.at(layerID)->init();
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
  this->initialInput = std::vector<double>(input);
  std::vector<double> nextInput = std::vector<double>(input);
  for (auto &layer : this->layers) {
    layer->forwardPropagation(nextInput);
    nextInput = std::vector<double>(layer->getActivationOutput());
  }
  this->output = nextInput;
}

void Network::fullBackwardPropagation(
    const std::vector<double> &predictedOutput,
    const std::vector<double> &actualOutput) {
  if (!this->ownedLossFunction) {
    throw std::logic_error("ownedLossFunction not set");
  }

  std::vector<double> dACurr =
      this->ownedLossFunction->getGradient(predictedOutput, actualOutput);

  for (int32_t i = this->layers.size() - 1; i >= 0; --i) {
    auto &thisLayer = this->layers.at(i);
    if (i == 0) {
      thisLayer->backwardPropagation(dACurr, this->initialInput);
      return;
    }
    auto &prevLayer = this->layers.at(i - 1);
    thisLayer->backwardPropagation(dACurr, prevLayer->getActivationOutput());
    dACurr = thisLayer->getDPreviousLayerOutput();
  }
}

// 6d

void Network::trainBatch(const std::vector<std::vector<double>> &inputs,
                         const std::vector<std::vector<double>> &actualOutputs,
                         std::size_t batchSize, int epochs,
                         double learningRate) {
  if (ownedLossFunction == nullptr) {
    throw std::logic_error("No LossFunction was specified for this Network.");
  }
  if (inputs.empty()) {
    throw std::invalid_argument("Parameter 'inputs' is empty.");
  }
  if (actualOutputs.empty()) {
    throw std::invalid_argument("Parameter 'actualOutputs' is empty.");
  }
  if (inputs.size() != actualOutputs.size()) {
    throw std::invalid_argument(
        "Size mismatch between inputs and actualOutputs.");
  }
  if (batchSize == 0) {
    throw std::invalid_argument(
        "Parameter 'batchSize' is not allowed to be zero.");
  }

  // idk if these are the right checks the task wants. If we remove,
  // Layer::getLayerInputSize/OutputSize can be removed too
  // if (this->layers.empty()) {
  //   throw std::logic_error("No Layers are specified for this Network");
  // }
  // for (size_t i = 0; i < inputs.size(); ++i) {
  //   if (inputs.at(i).size() != this->layers.front()->getLayerInputSize()) {
  //     throw std::invalid_argument("Size of inputs vectors do not match the "
  //                                 "first layers required input size.");
  //   }
  //   if (actualOutputs.at(i).size() !=
  //       this->layers.back()->getLayerOuputSize()) {
  //     throw std::invalid_argument("Size of actualOutputs vectors do not match
  //     "
  //                                 "the last layers output size.");
  //   }
  // }
  this->costHistory = std::vector<double>(epochs, 0.0);
  this->accuracyHistory = std::vector<double>(epochs, 0.0);

  for (size_t j = 0; j < epochs; j++) {

    double epochCost = 0.0;
    double epochAccuracy = 0.0;
    bool uncommitedWeights = false;

    for (size_t i = 0; i < inputs.size(); i++) {
      this->fullForwardPropagation(inputs.at(i));

      const std::vector<double> &predictedOutput = this->output;
      epochCost += this->ownedLossFunction->getCostValue(predictedOutput,
                                                         actualOutputs.at(i));
      epochAccuracy += this->ownedLossFunction->getAccuracyValue(
          predictedOutput, actualOutputs.at(i));

      uncommitedWeights = true;
      this->fullBackwardPropagation(predictedOutput, actualOutputs.at(i));
      if (i % batchSize == 0) {
        for (auto &v : this->layers) {
          v->commitToWeights(learningRate);
        }
        uncommitedWeights = false;
      }
    }

    if (uncommitedWeights) {

      for (auto &v : this->layers) {
        v->commitToWeights(learningRate);
      }
    }

    this->costHistory.at(j) = epochCost / inputs.size();
    this->accuracyHistory.at(j) = epochAccuracy / inputs.size();
  }
}

double Network::computeAccuracy(
    const std::vector<std::vector<double>> &inputs,
    const std::vector<std::vector<double>> &actualOutputs) {
  if (ownedLossFunction == nullptr) {
    throw std::logic_error("No LossFunction was specified for this Network.");
  }
  if (inputs.empty()) {
    throw std::invalid_argument("Parameter 'inputs' is empty.");
  }
  if (actualOutputs.empty()) {
    throw std::invalid_argument("Parameter 'actualOutputs' is empty.");
  }
  if (inputs.size() != actualOutputs.size()) {
    throw std::invalid_argument(
        "Size mismatch between inputs and actualOutputs.");
  }

  // put same error checks from trainBatch() here if they are correct

  double totalCorrect = 0.0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    this->fullForwardPropagation(inputs.at(i));
    totalCorrect += this->ownedLossFunction->getAccuracyValue(
        this->output, actualOutputs.at(i));
  }
  return totalCorrect / inputs.size();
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
