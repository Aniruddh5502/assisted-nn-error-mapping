---
Title: Assisted Neural Network Architecture for High Correlational Absolute error prediction in FEA Surrogate models.
Description: In this paper we note the study done to produce high correlation error estimation method for FEA surrogate models using supporting NN path to learn the error manifold of the primary models prediction.
draft: True
---
# Assisted Neural Network for High Correlation UQ in FEA Surrogate Models
## Abstract
FEA surrogates are widely used for abstracting away FEA simulations and reducing needed time to do predictions within confirmed accuracy limits. However the error estimation methods rely on theoratical properties of the data or the model, or the prediction as an substitute to construct the inference of error rather than training or learning the actual error from training data. In this paper we test out if the hypotheis that error fields are a function of the input vector and the function is governed by the main predicting model. And we test that in the FEA domain on a SDOF compliant mechanism of Accelerometer Geometry in Macro Scale predicting static structural and modal analysis results. Improving the correlation between the predicted estimate of error and actual absolute error from 0.2 avg in SNGP method and 0.4 avg in Ensemble Member Variance method to 0.8 avg in the new proposed method. And as SNGP was mainly for classification problems we consider the ensemble variance as the base case, and improved 50% over the baseline.

## Introduction
The backdrop of Uncertainity Quantification in FEA surrogate history is critically necessary for works that need to be reliable or must have a clear and realiable limit for each predictions accuracy, so decisions can be taken with large enough safety margins. But the available methods that are used to quanify error are not well monotoniocally or rank wise correlated well enough with the actual errors, and for that reason the confidence in these predictions becomes dull. Now to mitigate this issue, in this paper we propose a new method where we only use the simplest architectures possible but give a neural network a incentive to better approximate the error. And this makes the Error Mapper model learn the beahaviour of the main predictor surrogate model as a function of the input vector. For this comaprison benchmark we have shown the comparative data for SNGP adapted to regression tasks, Ensemble Neural Network case which use GP posterior and Ensemble Member Variance per prediction to estimate error sequentially.

In Ensemble Nural Network once the data is fixed on which is will be trained on, then the in training time the members converge into different weight distributions learning different features of the training data. And at prediction/Inference time, when the member models predicts similer things that is taken as an indeication of strong agreement among the members, and is considered confident answer, and vice versa. But they also can produce false positive and false negative as it is shown here which are harmful for confident predictions.

SNGP method computes posterior using the GP head to predict error estimation. Although it performs well in classification problems, in regression problems its constraints of lipszitct hurdles the ability to learn the solution space as its shown. It hampers learning as it prevents the model to scale the inputs using weigths. And thus its main performance is not that good.

We tackle these problems while producing high correlation with actual error predictions by making a structure with vanilla NN that is capable of learning normally, and use 2 of them. One for the predictions and second one for learning the error manifold of the previous model. This is the assisted neural network UQ for SDOF compliant mechanism parametric model simulation data of static structural and modal analysis.

**Summary of Contributions**:
1. Tested on real Datasets of Static structural and Modal Analysis of SDOF compliant mechanism.
2. Produced High(~0.8-0.9 most) correlation in both Spearman and Pearson Correlation between predicted error and actual error substantially higher than other methods as Ensemble Variance or SNGP methods.

